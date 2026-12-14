"""Experiment runner for Q-Plastic VQP 0.1 & 0.2.

Loads circuit definitions, optionally validates against a configured virtual
processor and applies a validated noise profile, enforces memory resource
limits, executes on the requested backend (``aer`` or ``reference``), and
atomically persists structured JSON records under ``results/``.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal

import numpy as np

from ..backends.aer_backend import execute_circuit, execute_noisy_circuit
from ..backends.reference_backend import MAX_REFERENCE_QUBITS, execute_reference
from ..core.config import QPlasticConfig
from ..core.resource_limits import (
    check_memory,
    get_memory_diagnostics,
    get_process_rss_bytes,
)
from ..noise import (
    NoiseBuildDetails,
    NoiseConfig,
    build_aer_noise_details,
    density_matrix_summary,
    evaluate_circuit_noise_provenance,
    validate_noise_config,
)
from ..processor import ProcessorConfig, ProcessorService, resolve_topology
from ..quantum.circuit_io import CircuitSpec, circuit_spec_to_gate_ops
from ..quantum.circuits import GateOp, build_circuit
from ..quantum.gates import Z
from ..quantum.states import (
    concurrence_two_qubit,
    expectation_value,
    probability_dict,
    purity,
    reduced_density_matrix_two_qubit,
    state_equal,
)
from . import definitions


def _get_results_dir(results_dir: pathlib.Path | None = None) -> pathlib.Path:
    if results_dir is not None:
        return results_dir
    cfg = QPlasticConfig.load_from_file()
    return cfg.root / "results"


def _dependency_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": platform.python_version()}
    for pkg in (
        "qplastic",
        "qiskit",
        "qiskit-aer",
        "numpy",
        "scipy",
        "typer",
        "pydantic",
        "pyyaml",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _git_commit_sha() -> str | None:
    try:
        root = pathlib.Path(__file__).resolve().parents[3]
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip() or None
    except Exception:
        return None


def _serialize_statevector(state: np.ndarray) -> List[Dict[str, float]]:
    return [{"real": float(c.real), "imag": float(c.imag)} for c in state]


def _serialize_density_matrix(rho: np.ndarray) -> List[List[Dict[str, float]]]:
    return [[{"real": float(c.real), "imag": float(c.imag)} for c in row] for row in rho]


def _compute_observable_stats_from_counts(
    counts: Dict[str, int], n_qubits: int
) -> Dict[str, float]:
    """Compute Z-basis expectation values and ZZ correlation from bitstring counts."""
    total = sum(counts.values())
    if total == 0 or not all(len(b) == n_qubits for b in counts):
        return {}
    if n_qubits == 1:
        ez0 = sum((1.0 if b[0] == "0" else -1.0) * c for b, c in counts.items()) / total
        return {"E[Z0]": float(ez0)}
    if n_qubits == 2:
        ez0 = sum((1.0 if b[0] == "0" else -1.0) * c for b, c in counts.items()) / total
        ez1 = sum((1.0 if b[1] == "0" else -1.0) * c for b, c in counts.items()) / total
        ez0z1 = (
            sum(
                (1.0 if b[0] == "0" else -1.0) * (1.0 if b[1] == "0" else -1.0) * c
                for b, c in counts.items()
            )
            / total
        )
        c_zz = ez0z1 - ez0 * ez1
        return {
            "E[Z0]": float(ez0),
            "E[Z1]": float(ez1),
            "E[Z0Z1]": float(ez0z1),
            "C_ZZ": float(c_zz),
        }
    return {}


def _compute_state_analysis(state: np.ndarray, n_qubits: int) -> Dict[str, Any]:
    """Compute state-based observables and (for 2 qubits) entanglement metrics."""
    analysis: Dict[str, Any] = {}
    if n_qubits == 1:
        analysis["observables"] = {"E[Z0]": expectation_value(state, Z)}
    elif n_qubits == 2:
        z0 = np.kron(Z, np.eye(2, dtype=np.complex128))
        z1 = np.kron(np.eye(2, dtype=np.complex128), Z)
        z0z1 = np.kron(Z, Z)
        ez0 = expectation_value(state, z0)
        ez1 = expectation_value(state, z1)
        ez0z1 = expectation_value(state, z0z1)
        analysis["observables"] = {
            "E[Z0]": ez0,
            "E[Z1]": ez1,
            "E[Z0Z1]": ez0z1,
            "C_ZZ": ez0z1 - ez0 * ez1,
        }
        rho0 = reduced_density_matrix_two_qubit(state, keep_qubit=0)
        conc = concurrence_two_qubit(state)
        pur0 = purity(rho0)
        analysis["entanglement"] = {
            "method": "wootters_concurrence_and_reduced_purity",
            "concurrence": conc,
            "reduced_purity_q0": pur0,
            "is_entangled": bool(conc > 1e-6),
        }
    return analysis


def _load_circuit(name: str) -> tuple[str, int, List[Any]]:
    canon = definitions.canonical_experiment_name(name)
    circuit_func = getattr(definitions, f"{canon}_circuit")
    ops = circuit_func()
    n_qubits = max((max(op.targets) for op in ops), default=-1) + 1
    return canon, n_qubits, ops


def _atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _deserialize_statevector(items: List[Dict[str, float]]) -> np.ndarray:
    return np.array([complex(d["real"], d["imag"]) for d in items], dtype=np.complex128)


def _deserialize_density_matrix(rows: List[List[Dict[str, float]]]) -> np.ndarray:
    return np.array(
        [[complex(d["real"], d["imag"]) for d in row] for row in rows],
        dtype=np.complex128,
    )


def _execute_and_record(
    *,
    display_name: str,
    n_qubits: int,
    gate_ops: List[GateOp],
    backend: str = "aer",
    shots: int = 1024,
    seed: int | None = None,
    results_dir: pathlib.Path | None = None,
    processor: str | pathlib.Path | ProcessorConfig | None = None,
    noise_profile: str | pathlib.Path | NoiseConfig | None = None,
    device_noise: bool = False,
    theo_probs: Dict[str, float] | None = None,
    theo_state: np.ndarray | None = None,
    measurements: List[int] | None = None,
) -> Dict[str, Any]:
    """Shared execution and atomic JSON persistence pipeline."""
    start = time.perf_counter()

    # Optional processor configuration
    proc_service: ProcessorService | None = None
    proc_cfg: ProcessorConfig | None = None
    if processor is not None:
        proc_cfg = (
            processor if isinstance(processor, ProcessorConfig) else ProcessorConfig.load(processor)
        )
        proc_service = ProcessorService(proc_cfg)

    # Optional noise profile (defensive snapshot tied to recorded hash)
    noise_cfg: NoiseConfig | None = None
    noise_cfg_hash: str | None = None
    noise_details: NoiseBuildDetails | None = None
    aer_noise_model = None
    if noise_profile is not None:
        loaded_noise = (
            noise_profile
            if isinstance(noise_profile, NoiseConfig)
            else NoiseConfig.load(noise_profile)
        )
        noise_cfg = loaded_noise.model_copy(deep=True)
        validate_noise_config(noise_cfg)
        noise_cfg_hash = noise_cfg.hash()
        noise_details = build_aer_noise_details(noise_cfg)
        aer_noise_model = noise_details.noise_model
    if device_noise and proc_service is None:
        raise ValueError("Device-derived noise requires a processor configuration")
    if device_noise and noise_profile is not None:
        raise ValueError("Choose either a noise profile or device-derived noise")

    backend_norm = backend.strip().lower()
    if backend_norm not in ("aer", "reference"):
        raise ValueError(f"Unsupported backend {backend!r}. Expected 'aer' or 'reference'.")
    if aer_noise_model is not None and backend_norm != "aer":
        raise ValueError("Noisy simulation requires the 'aer' backend.")

    ref_state: np.ndarray | None = None
    ref_probs: Dict[str, float] | None = None
    if n_qubits <= MAX_REFERENCE_QUBITS:
        ref_state = execute_reference(gate_ops, n_qubits)
        ref_probs = probability_dict(ref_state, n_qubits)

    exec_prov = None
    if proc_service is not None:
        exec_res = proc_service.execute(
            gate_ops,
            n_qubits=n_qubits,
            backend=backend_norm,
            shots=shots,
            seed=seed,
            noise_profile=noise_cfg,
            device_noise=device_noise,
            measurements=measurements,
        )
        sim_method = exec_res.simulator_method
        counts = exec_res.counts
        aer_state = exec_res.statevector
        noisy_dm = exec_res.density_matrix
        transpiled_gate_counts = exec_res.transpiled_gate_counts
        density_validation = exec_res.density_validation
        exec_prov = exec_res.noise_provenance
        if exec_res.noise_details is not None:
            noise_details = exec_res.noise_details
        if exec_res.noise_config_hash is not None:
            noise_cfg_hash = exec_res.noise_config_hash
    else:
        sim_method_mem: Literal["statevector", "density"] = (
            "density" if aer_noise_model is not None else "statevector"
        )
        check_memory(n_qubits, method=sim_method_mem)
        if backend_norm == "aer":
            if aer_noise_model is not None:
                noisy_res = execute_noisy_circuit(
                    gate_ops,
                    n_qubits,
                    noise_model=aer_noise_model,
                    shots=shots,
                    seed=seed,
                    measurements=measurements,
                )
                sim_method = noisy_res.simulator_method
                counts = noisy_res.counts
                aer_state = None
                noisy_dm = noisy_res.density_matrix
                transpiled_gate_counts = noisy_res.transpiled_gate_counts
                density_validation = noisy_res.density_validation
            else:
                sim_method = "statevector"
                counts, aer_state = execute_circuit(
                    gate_ops, n_qubits, shots=shots, seed=seed, measurements=measurements
                )
                noisy_dm = None
                transpiled_gate_counts = None
                density_validation = None
        else:
            if ref_state is None:
                raise ValueError(
                    f"Reference NumPy backend is limited to <= {MAX_REFERENCE_QUBITS} qubits"
                )
            sim_method = "numpy_local_reference"
            counts = None
            aer_state = None
            noisy_dm = None
            transpiled_gate_counts = None
            density_validation = None

    experiment_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if backend_norm == "aer" and counts is not None:
        total = sum(counts.values())
        if theo_probs is not None:
            measured_probs = {
                bitstr: counts.get(bitstr, 0) / total for bitstr in sorted(theo_probs.keys())
            }
            for k, v in counts.items():
                if k not in measured_probs:
                    measured_probs[k] = v / total
        else:
            measured_probs = {bitstr: c / total for bitstr, c in sorted(counts.items())}
        sampled_observables = _compute_observable_stats_from_counts(counts, n_qubits)

        if noisy_dm is not None:
            dm_summary = density_matrix_summary(noisy_dm, reference_state=theo_state)
            result: Dict[str, Any] = {
                "counts": counts,
                "measured_probabilities": measured_probs,
                "theoretical_probabilities": theo_probs,
                "reference_probabilities": ref_probs,
                "reference_statevector": (
                    _serialize_statevector(ref_state) if ref_state is not None else None
                ),
                "noisy_density_matrix": _serialize_density_matrix(noisy_dm),
                "density_summary": dm_summary,
                "density_validation": density_validation,
                "transpiled_gate_counts": transpiled_gate_counts,
                "sampled_observables": sampled_observables,
                "entanglement": {
                    "method": "mixed_state_concurrence_unavailable",
                    "available": False,
                    "reason": (
                        "Pure-state Wootters concurrence is not valid for general mixed states."
                    ),
                },
            }
        else:
            assert aer_state is not None
            state_analysis = _compute_state_analysis(aer_state, n_qubits)
            result = {
                "counts": counts,
                "measured_probabilities": measured_probs,
                "theoretical_probabilities": theo_probs,
                "reference_probabilities": ref_probs,
                "aer_statevector": _serialize_statevector(aer_state),
                "reference_statevector": (
                    _serialize_statevector(ref_state) if ref_state is not None else None
                ),
                "matches_reference_state": (
                    state_equal(aer_state, ref_state) if ref_state is not None else None
                ),
                "matches_theoretical_state": (
                    state_equal(aer_state, theo_state) if theo_state is not None else None
                ),
                "sampled_observables": sampled_observables,
                **state_analysis,
            }
    else:
        assert ref_state is not None
        state_analysis = _compute_state_analysis(ref_state, n_qubits)
        result = {
            "counts": None,
            "measured_probabilities": None,
            "theoretical_probabilities": theo_probs,
            "reference_probabilities": ref_probs,
            "reference_statevector": _serialize_statevector(ref_state),
            "matches_theoretical_state": (
                state_equal(ref_state, theo_state) if theo_state is not None else None
            ),
            **state_analysis,
        }

    duration = time.perf_counter() - start
    versions = _dependency_versions()
    mem_diag = get_memory_diagnostics()
    rss = get_process_rss_bytes()
    mem_diag["process_rss_bytes"] = rss
    mem_diag["rss_measurement_status"] = "available" if rss is not None else "unavailable"
    couplings_meta = (
        [c.model_dump() for c in resolve_topology(proc_cfg)] if proc_cfg is not None else None
    )
    meas_list = list(measurements) if measurements is not None else list(range(n_qubits))
    circuit_noise_prov = (
        exec_prov
        if exec_prov is not None
        else evaluate_circuit_noise_provenance(
            noise_cfg,
            noise_details,
            transpiled_gate_counts,
            meas_list,
        )
    )
    noise_details_meta: Dict[str, Any] | None = None
    if noise_details is not None:
        noise_details_meta = noise_details.to_metadata()
        noise_details_meta["profile_effective_channels"] = list(noise_details.effective_channels)
        noise_details_meta.update(circuit_noise_prov.to_metadata())
        noise_details_meta["effective_noise_applied"] = circuit_noise_prov.noise_applied_to_circuit

    metadata: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "experiment": display_name,
        "qplastic_version": versions.get("qplastic"),
        "git_commit_sha": _git_commit_sha(),
        "processor_name": proc_cfg.name if proc_cfg is not None else None,
        "processor_config": proc_cfg.to_dict() if proc_cfg is not None else None,
        "processor_config_hash": proc_cfg.hash() if proc_cfg is not None else None,
        "connectivity": couplings_meta,
        "actual_precision": "complex128",
        "circuit_specification": [
            {"gate": op.name, "targets": list(op.targets), "params": list(op.params)}
            for op in gate_ops
        ],
        "measurements": meas_list,
        "backend": backend_norm,
        "simulator_method": sim_method,
        "n_qubits": n_qubits,
        "shots": shots if backend_norm == "aer" else None,
        "seed": seed,
        "noise_enabled": circuit_noise_prov.noise_applied_to_circuit,
        "noise_config": noise_cfg.to_dict() if noise_cfg is not None else None,
        "noise_config_hash": noise_cfg_hash,
        "noise_provenance": noise_cfg.provenance if noise_cfg is not None else None,
        "noise_details": noise_details_meta,
        "device_noise_details": (
            exec_res.device_noise_metadata if proc_service is not None else None
        ),
        "noise_provenance_details": circuit_noise_prov.to_metadata(),
        "timestamp": timestamp,
        "duration_seconds": duration,
        "process_rss_bytes": rss,
        "memory_measurement_status": "available" if rss is not None else "unavailable",
        "memory_diagnostics": mem_diag,
        "dependency_versions": versions,
        "status": "completed",
    }

    target_dir = _get_results_dir(results_dir)
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = target_dir / f"{ts_slug}_{display_name}_{experiment_id}.json"
    payload: Dict[str, Any] = {
        "metadata": metadata,
        "result": result,
        "artifact_path": str(out_path),
    }
    _atomic_write_json(out_path, payload)
    return payload


def run_experiment(
    name: str,
    *,
    backend: str = "aer",
    shots: int = 1024,
    seed: int | None = None,
    results_dir: pathlib.Path | None = None,
    processor: str | pathlib.Path | ProcessorConfig | None = None,
    noise_profile: str | pathlib.Path | NoiseConfig | None = None,
    device_noise: bool = False,
) -> Dict[str, Any]:
    """Execute a predefined experiment, persist results atomically, and return the record."""
    canon_name, n_qubits, gate_ops = _load_circuit(name)
    display_name = canon_name.replace("_", "-")
    theo_probs = definitions.theoretical_probabilities(canon_name)
    theo_state = definitions.theoretical_statevector(canon_name)
    return _execute_and_record(
        display_name=display_name,
        n_qubits=n_qubits,
        gate_ops=gate_ops,
        backend=backend,
        shots=shots,
        seed=seed,
        results_dir=results_dir,
        processor=processor,
        noise_profile=noise_profile,
        device_noise=device_noise,
        theo_probs=theo_probs,
        theo_state=theo_state,
    )


def run_circuit_spec(
    spec: CircuitSpec,
    *,
    backend: str = "aer",
    shots: int = 1024,
    seed: int | None = None,
    results_dir: pathlib.Path | None = None,
    processor: str | pathlib.Path | ProcessorConfig | None = None,
    noise_profile: str | pathlib.Path | NoiseConfig | None = None,
    device_noise: bool = False,
) -> Dict[str, Any]:
    """Execute a user-defined :class:`CircuitSpec` and atomically persist the record."""
    gate_ops = circuit_spec_to_gate_ops(spec)
    safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in spec.name) or "custom"
    return _execute_and_record(
        display_name=safe_name,
        n_qubits=spec.n_qubits,
        gate_ops=gate_ops,
        backend=backend,
        shots=shots,
        seed=seed,
        results_dir=results_dir,
        processor=processor,
        noise_profile=noise_profile,
        device_noise=device_noise,
        measurements=spec.measurements,
    )


def replay_experiment(
    exp_id: str,
    *,
    results_dir: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Reconstruct and replay a stored experiment record, verifying hashes and outputs."""
    record = show_experiment(exp_id, results_dir=results_dir)
    meta = record.get("metadata", {})
    orig_res = record.get("result", {})

    if "circuit_specification" not in meta or "n_qubits" not in meta:
        raise ValueError(
            f"Experiment {exp_id!r} lacks circuit_specification/n_qubits "
            "(legacy record cannot be replayed)"
        )

    n_qubits = int(meta["n_qubits"])
    gate_seq = [
        (item["gate"], tuple(item["targets"]), tuple(item.get("params", [])))
        for item in meta["circuit_specification"]
    ]
    gate_ops = build_circuit(gate_seq, n_qubits)

    proc_cfg: ProcessorConfig | None = None
    proc_hash_match: bool | None = None
    if meta.get("processor_config") is not None:
        proc_cfg = ProcessorConfig.model_validate(meta["processor_config"])
        proc_hash_match = proc_cfg.hash() == meta.get("processor_config_hash")
        if not proc_hash_match:
            raise ValueError(
                "Restored ProcessorConfig hash does not match stored processor_config_hash"
            )

    noise_cfg: NoiseConfig | None = None
    noise_hash_match: bool | None = None
    aer_noise_model = None
    if meta.get("noise_config") is not None:
        noise_cfg = NoiseConfig.model_validate(meta["noise_config"])
        noise_hash_match = noise_cfg.hash() == meta.get("noise_config_hash")
        if not noise_hash_match:
            raise ValueError("Restored NoiseConfig hash does not match stored noise_config_hash")
        aer_noise_model = build_aer_noise_details(noise_cfg).noise_model

    backend_norm = str(meta.get("backend", "aer")).strip().lower()
    shots = int(meta["shots"]) if meta.get("shots") is not None else 1024
    seed = meta.get("seed")
    measurements = meta.get("measurements")
    deterministic = backend_norm == "reference" or seed is not None

    state_match: bool | None = None
    density_match: bool | None = None
    counts_match: bool | None = None

    if proc_cfg is not None:
        proc_service = ProcessorService(proc_cfg)
        exec_res = proc_service.execute(
            gate_ops,
            n_qubits=n_qubits,
            backend=backend_norm,
            shots=shots,
            seed=seed,
            noise_model=aer_noise_model,
            device_noise=meta.get("device_noise_details") is not None,
            measurements=measurements,
        )
        new_sim_method = exec_res.simulator_method
        new_counts = exec_res.counts
        new_sv = exec_res.statevector
        new_dm = exec_res.density_matrix
    elif backend_norm == "reference":
        new_sim_method = "numpy_local_reference"
        new_counts = None
        new_sv = execute_reference(gate_ops, n_qubits)
        new_dm = None
    elif aer_noise_model is not None:
        noisy_res = execute_noisy_circuit(
            gate_ops,
            n_qubits,
            noise_model=aer_noise_model,
            shots=shots,
            seed=seed,
            measurements=measurements,
        )
        new_sim_method = noisy_res.simulator_method
        new_counts = noisy_res.counts
        new_sv = None
        new_dm = noisy_res.density_matrix
    else:
        new_sim_method = "statevector"
        new_counts, new_sv = execute_circuit(
            gate_ops, n_qubits, shots=shots, seed=seed, measurements=measurements
        )
        new_dm = None

    unavailable_reasons: Dict[str, str] = {}
    if new_sv is not None:
        orig_sv_key = "aer_statevector" if backend_norm == "aer" else "reference_statevector"
        if orig_res.get(orig_sv_key) is not None:
            state_match = state_equal(new_sv, _deserialize_statevector(orig_res[orig_sv_key]))
        else:
            unavailable_reasons["state_match"] = f"Stored record lacks {orig_sv_key}"
    else:
        unavailable_reasons["state_match"] = (
            "No pure statevector produced (density-matrix noisy execution)"
        )

    if new_dm is not None:
        if orig_res.get("noisy_density_matrix") is not None:
            density_match = bool(
                np.allclose(
                    new_dm, _deserialize_density_matrix(orig_res["noisy_density_matrix"]), atol=1e-9
                )
            )
        else:
            unavailable_reasons["density_match"] = "Stored record lacks noisy_density_matrix"
    else:
        unavailable_reasons["density_match"] = "No density matrix produced (ideal execution)"

    if new_counts is not None and orig_res.get("counts") is not None:
        if deterministic:
            counts_match = new_counts == orig_res["counts"]
        else:
            unavailable_reasons["counts_match"] = "Stochastic unseeded execution (seed is None)"
    else:
        unavailable_reasons["counts_match"] = "Backend does not produce shot counts"

    stored_sim_method = meta.get("simulator_method")
    simulator_method_match: bool | None = (
        new_sim_method == stored_sim_method if stored_sim_method is not None else None
    )

    return {
        "experiment_id": meta.get("experiment_id"),
        "backend": backend_norm,
        "simulator_method": new_sim_method,
        "simulator_method_match": simulator_method_match,
        "measurements": list(measurements) if measurements is not None else list(range(n_qubits)),
        "deterministic": deterministic,
        "processor_hash_match": proc_hash_match,
        "noise_hash_match": noise_hash_match,
        "state_match": state_match,
        "density_match": density_match,
        "counts_match": counts_match,
        "comparison_unavailable_reasons": unavailable_reasons,
    }


def list_experiments(results_dir: pathlib.Path | None = None) -> List[Dict[str, Any]]:
    """Return metadata dictionaries for all stored experiments, newest first."""
    target_dir = _get_results_dir(results_dir)
    if not target_dir.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for p in target_dir.glob("*.json"):
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            meta = data.get("metadata")
            if isinstance(meta, dict):
                records.append(meta)
        except Exception:
            continue
    records.sort(key=lambda m: m.get("timestamp", ""), reverse=True)
    return records


def show_experiment(exp_id: str, results_dir: pathlib.Path | None = None) -> Dict[str, Any]:
    """Load and return the full JSON record for ``exp_id`` (exact or unique prefix)."""
    target_dir = _get_results_dir(results_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Experiment ID {exp_id!r} not found (no results directory)")
    exact = list(target_dir.glob(f"*_{exp_id}.json"))
    if len(exact) == 1:
        with exact[0].open("r", encoding="utf-8") as f:
            return json.load(f)
    matches = []
    for p in target_dir.glob("*.json"):
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            eid = str(data.get("metadata", {}).get("experiment_id", ""))
            if eid == exp_id or eid.startswith(exp_id):
                matches.append(data)
        except Exception:
            continue
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous experiment ID prefix {exp_id!r}; matches {len(matches)} records"
        )
    raise FileNotFoundError(f"Experiment ID {exp_id!r} not found")


__all__ = [
    "run_experiment",
    "run_circuit_spec",
    "replay_experiment",
    "list_experiments",
    "show_experiment",
]
