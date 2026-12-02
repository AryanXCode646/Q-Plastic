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
from ..backends.reference_backend import execute_reference
from ..core.config import QPlasticConfig
from ..core.resource_limits import check_memory, get_process_rss_bytes
from ..noise import (
    NoiseConfig,
    build_aer_noise_model,
    density_matrix_summary,
    validate_noise_config,
)
from ..processor import ProcessorConfig, ProcessorService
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
    if total == 0:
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


def run_experiment(
    name: str,
    *,
    backend: str = "aer",
    shots: int = 1024,
    seed: int | None = None,
    results_dir: pathlib.Path | None = None,
    processor: str | pathlib.Path | None = None,
    noise_profile: str | pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Execute an experiment, persist results atomically, and return the record."""
    start = time.perf_counter()
    canon_name, n_qubits, gate_ops = _load_circuit(name)
    display_name = canon_name.replace("_", "-")

    # Optional processor configuration
    proc_service: ProcessorService | None = None
    proc_cfg: ProcessorConfig | None = None
    if processor is not None:
        proc_service = ProcessorService.from_yaml(processor)
        proc_cfg = proc_service.config

    # Optional noise profile
    noise_cfg: NoiseConfig | None = None
    aer_noise_model = None
    if noise_profile is not None:
        noise_cfg = NoiseConfig.load(noise_profile)
        validate_noise_config(noise_cfg)
        aer_noise_model = build_aer_noise_model(noise_cfg)

    backend_norm = backend.strip().lower()
    if backend_norm not in ("aer", "reference"):
        raise ValueError(f"Unsupported backend {backend!r}. Expected 'aer' or 'reference'.")
    if aer_noise_model is not None and backend_norm != "aer":
        raise ValueError("Noisy simulation requires the 'aer' backend.")

    theo_probs = definitions.theoretical_probabilities(canon_name)
    theo_state = definitions.theoretical_statevector(canon_name)
    ref_state = execute_reference(gate_ops, n_qubits)
    ref_probs = probability_dict(ref_state, n_qubits)

    if proc_service is not None:
        exec_res = proc_service.execute(
            gate_ops,
            n_qubits=n_qubits,
            backend=backend_norm,
            shots=shots,
            seed=seed,
            noise_model=aer_noise_model,
        )
        sim_method = exec_res.simulator_method
        counts = exec_res.counts
        aer_state = exec_res.statevector
        noisy_dm = exec_res.density_matrix
        transpiled_gate_counts = exec_res.transpiled_gate_counts
        density_validation = exec_res.density_validation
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
                )
                sim_method = noisy_res.simulator_method
                counts = noisy_res.counts
                aer_state = None
                noisy_dm = noisy_res.density_matrix
                transpiled_gate_counts = noisy_res.transpiled_gate_counts
                density_validation = noisy_res.density_validation
            else:
                sim_method = "statevector"
                counts, aer_state = execute_circuit(gate_ops, n_qubits, shots=shots, seed=seed)
                noisy_dm = None
                transpiled_gate_counts = None
                density_validation = None
        else:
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
        measured_probs = {
            bitstr: counts.get(bitstr, 0) / total for bitstr in sorted(theo_probs.keys())
        }
        for k, v in counts.items():
            if k not in measured_probs:
                measured_probs[k] = v / total
        sampled_observables = _compute_observable_stats_from_counts(counts, n_qubits)

        if noisy_dm is not None:
            dm_summary = density_matrix_summary(noisy_dm, reference_state=theo_state)
            result: Dict[str, Any] = {
                "counts": counts,
                "measured_probabilities": measured_probs,
                "theoretical_probabilities": theo_probs,
                "reference_probabilities": ref_probs,
                "reference_statevector": _serialize_statevector(ref_state),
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
                "reference_statevector": _serialize_statevector(ref_state),
                "matches_reference_state": state_equal(aer_state, ref_state),
                "matches_theoretical_state": state_equal(aer_state, theo_state),
                "sampled_observables": sampled_observables,
                **state_analysis,
            }
    else:
        state_analysis = _compute_state_analysis(ref_state, n_qubits)
        result = {
            "counts": None,
            "measured_probabilities": None,
            "theoretical_probabilities": theo_probs,
            "reference_probabilities": ref_probs,
            "reference_statevector": _serialize_statevector(ref_state),
            "matches_theoretical_state": state_equal(ref_state, theo_state),
            **state_analysis,
        }

    duration = time.perf_counter() - start
    versions = _dependency_versions()
    metadata: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "experiment": display_name,
        "qplastic_version": versions.get("qplastic"),
        "git_commit_sha": _git_commit_sha(),
        "processor_name": proc_cfg.name if proc_cfg is not None else None,
        "processor_config": proc_cfg.to_dict() if proc_cfg is not None else None,
        "processor_config_hash": proc_cfg.hash() if proc_cfg is not None else None,
        "connectivity": (
            [c.model_dump() for c in (proc_cfg.topology.couplings or [])]
            if proc_cfg is not None
            else None
        ),
        "circuit_specification": [
            {"gate": op.name, "targets": list(op.targets), "params": list(op.params)}
            for op in gate_ops
        ],
        "backend": backend_norm,
        "simulator_method": sim_method,
        "n_qubits": n_qubits,
        "shots": shots if backend_norm == "aer" else None,
        "seed": seed,
        "noise_enabled": bool(aer_noise_model is not None),
        "noise_config": noise_cfg.to_dict() if noise_cfg is not None else None,
        "noise_config_hash": noise_cfg.hash() if noise_cfg is not None else None,
        "noise_provenance": noise_cfg.provenance if noise_cfg is not None else None,
        "timestamp": timestamp,
        "duration_seconds": duration,
        "process_rss_bytes": get_process_rss_bytes(),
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


__all__ = ["run_experiment", "list_experiments", "show_experiment"]
