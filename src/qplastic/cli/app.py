"""Command-line interface for Q-Plastic VQP 0.2."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Optional

import typer

from ..backends.aer_backend import execute_circuit
from ..backends.reference_backend import execute_reference
from ..core.resource_limits import estimate_memory, get_memory_diagnostics
from ..experiments.definitions import bell_state_circuit
from ..experiments.qaoa import run_qaoa_maxcut
from ..experiments.runner import (
    list_experiments,
    replay_experiment,
    run_circuit_spec,
    run_experiment,
    show_experiment,
)
from ..experiments.vqe import run_vqe_ising
from ..processor import (
    ProcessorConfig,
    analyze_processor_sensitivity,
    assess_processor_design,
    characterize_processor,
    compare_calibration_snapshots,
    compare_processor_designs,
    compile_and_schedule,
    load_calibration,
    load_calibration_snapshot,
    resolve_topology,
    verify_compilation_equivalence,
)
from ..quantum.circuit_io import circuit_spec_to_gate_ops, load_circuit_spec
from ..quantum.states import state_equal

app = typer.Typer(
    name="qplastic",
    help="Q-Plastic VQP 0.2.2 — Configurable Virtual Quantum Processor CLI",
    no_args_is_help=True,
)
experiment_app = typer.Typer(
    help="Run, list, inspect, and replay quantum simulation experiments.",
    no_args_is_help=True,
)
processor_app = typer.Typer(
    help="Validate and inspect virtual quantum processor configurations.",
    no_args_is_help=True,
)
circuit_app = typer.Typer(
    help="Validate and execute user-defined JSON quantum circuits.",
    no_args_is_help=True,
)
workload_app = typer.Typer(help="Run research workloads and persist reproducible records.")
app.add_typer(experiment_app, name="experiment")
app.add_typer(processor_app, name="processor")
app.add_typer(circuit_app, name="circuit")
app.add_typer(workload_app, name="workload")


@app.command()
def doctor() -> None:
    """Inspect local environment, dependencies, memory limits, and run a 2-qubit self-check."""
    import importlib.metadata

    typer.echo("=== Q-Plastic Doctor ===")
    typer.echo(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    typer.echo(f"Python: {platform.python_version()} ({sys.executable})")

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
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "NOT INSTALLED"
        typer.echo(f"  {pkg}: {ver}")

    diag = get_memory_diagnostics()
    req_2q = estimate_memory(2, "statevector")
    if diag["effective_available_bytes"] is not None:
        typer.echo(
            f"Available RAM: {diag['effective_available_bytes'] / (1024**2):.1f} MiB "
            f"(status={diag['measurement_status']})"
        )
        if diag["cgroup_limit_bytes"] is not None:
            typer.echo(
                f"Cgroup ({diag['cgroup_version']}): "
                f"limit={diag['cgroup_limit_bytes'] / (1024**2):.1f} MiB, "
                f"available={diag['cgroup_available_bytes'] / (1024**2):.1f} MiB"
            )
    else:
        typer.echo(
            f"Available RAM: unavailable (fallback policy budget: "
            f"{diag['fallback_budget_bytes'] / (1024**2):.1f} MiB)"
        )
    typer.echo(f"2-qubit statevector memory estimate: {req_2q} bytes")

    ops = bell_state_circuit()
    ref_sv = execute_reference(ops, 2)
    counts, aer_sv = execute_circuit(ops, 2, shots=256, seed=42)
    ok = state_equal(ref_sv, aer_sv) and sum(counts.values()) == 256
    typer.echo(f"2-qubit Bell-state self-check (Aer vs NumPy): {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise typer.Exit(code=1)


@processor_app.command("validate")
def processor_validate(
    path: str = typer.Argument(..., help="Path to processor YAML configuration file"),
) -> None:
    """Load and validate a virtual processor YAML configuration."""
    try:
        cfg = ProcessorConfig.load(path)
        couplings = resolve_topology(cfg)
    except Exception as exc:
        typer.secho(f"Validation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Processor valid: {cfg.name} ({cfg.model_type})")
    typer.echo(f"  Qubits:      {cfg.qubits} ({cfg.qubit_ids})")
    typer.echo(f"  Topology:    {cfg.topology.type} ({len(couplings)} couplings)")
    typer.echo(f"  1Q gates:    {cfg.gate_set.single_qubit}")
    typer.echo(f"  2Q gates:    {cfg.gate_set.two_qubit}")
    typer.echo(
        f"  Backend:     {cfg.simulation.default_backend} (precision={cfg.simulation.precision})"
    )
    typer.echo(f"  Config hash: {cfg.hash()}")


@processor_app.command("characterize")
def processor_characterize(
    path: str = typer.Argument(..., help="Path to version-1 calibration YAML"),
    processor_base: Optional[str] = typer.Option(
        None, "--processor-base", help="Base processor YAML required for CSV calibration"
    ),
    dataset_id: Optional[str] = typer.Option(None, "--dataset-id", help="CSV dataset identifier"),
    field_map: Optional[str] = typer.Option(
        None, "--field-map", help="JSON mapping from canonical CSV fields to column names"
    ),
) -> None:
    """Validate imported calibration data and report parameter completeness."""
    try:
        mapping = json.loads(field_map) if field_map is not None else None
        if mapping is not None and not isinstance(mapping, dict):
            raise ValueError("--field-map must be a JSON object")
        cfg = load_calibration(
            path,
            processor_base=processor_base,
            dataset_id=dataset_id,
            field_map=mapping,
        )
        report = characterize_processor(cfg)
    except Exception as exc:
        typer.secho(f"Calibration failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@processor_app.command("compare-calibration")
def processor_compare_calibration(
    older_path: str = typer.Argument(..., help="Earlier processor or calibration snapshot"),
    newer_path: str = typer.Argument(..., help="Later processor or calibration snapshot"),
    output: str = typer.Option(
        "results/calibration-comparison.json", "--output", help="Comparison report path"
    ),
) -> None:
    """Compare two processor calibration snapshots without imputing missing values."""
    try:
        older = load_calibration_snapshot(older_path)
        newer = load_calibration_snapshot(newer_path)
        report = compare_calibration_snapshots(older, newer, output_path=output)
    except (FileNotFoundError, ValueError, OSError) as exc:
        typer.secho(f"Calibration comparison failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@processor_app.command("inspect")
def processor_inspect(
    path: str = typer.Argument(..., help="Path to processor YAML configuration"),
) -> None:
    """Validate a virtual processor and report declared parameter completeness."""
    try:
        cfg = ProcessorConfig.load(path)
        report = characterize_processor(cfg)
        report["model_type"] = cfg.model_type
        report["topology"] = cfg.topology.type
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Inspection failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@workload_app.command("qaoa-maxcut")
def workload_qaoa_maxcut(
    n_qubits: int = typer.Option(..., "--qubits", min=1, max=12),
    edge: list[str] = typer.Option(..., "--edge", help="Edge as u,v; repeat for each graph edge"),
    depth: int = typer.Option(1, "--depth", min=1),
    seed: int = typer.Option(7, "--seed"),
    maxiter: int = typer.Option(150, "--maxiter", min=1),
    shots: Optional[int] = typer.Option(
        None, "--shots", min=1, help="Finite-shot objective evaluations"
    ),
    output_dir: str = typer.Option("results/qaoa", "--output-dir"),
) -> None:
    """Run QAOA MaxCut and compare against the exact classical optimum."""
    try:
        edges = []
        for item in edge:
            parts = item.split(",")
            if len(parts) != 2:
                raise ValueError(f"Invalid edge {item!r}; expected u,v")
            edges.append((int(parts[0]), int(parts[1])))
        record = run_qaoa_maxcut(
            n_qubits,
            edges,
            p=depth,
            seed=seed,
            maxiter=maxiter,
            shots=shots,
            results_dir=output_dir,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.secho(f"Workload failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(record, indent=2, sort_keys=True))


@workload_app.command("vqe-ising")
def workload_vqe_ising(
    n_qubits: int = typer.Option(..., "--qubits", min=1, max=8),
    edge: list[str] = typer.Option(..., "--edge", help="Coupled pair as u,v; repeat as needed"),
    coupling: float = typer.Option(1.0, "--coupling"),
    field: float = typer.Option(1.0, "--field"),
    layers: int = typer.Option(2, "--layers", min=1),
    seed: int = typer.Option(7, "--seed"),
    maxiter: int = typer.Option(200, "--maxiter", min=1),
    shots: Optional[int] = typer.Option(
        None, "--shots", min=1, help="Shots per Pauli term and objective evaluation"
    ),
    output_dir: str = typer.Option("results/vqe", "--output-dir"),
) -> None:
    """Run VQE for a transverse-field Ising model and compare with exact diagonalization."""
    try:
        edges = []
        for item in edge:
            parts = item.split(",")
            if len(parts) != 2:
                raise ValueError(f"Invalid edge {item!r}; expected u,v")
            edges.append((int(parts[0]), int(parts[1])))
        record = run_vqe_ising(
            n_qubits,
            edges,
            coupling=coupling,
            field=field,
            layers=layers,
            seed=seed,
            maxiter=maxiter,
            shots=shots,
            results_dir=output_dir,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.secho(f"Workload failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(record, indent=2, sort_keys=True))


@workload_app.command("compare-circuit")
def workload_compare_circuit(
    circuit_path: str = typer.Argument(..., help="Versioned JSON logical circuit"),
    processor: list[str] = typer.Option(
        ..., "--processor", help="Candidate processor YAML; repeat at least twice"
    ),
    output: str = typer.Option("results/design-comparison.json", "--output"),
    shots: int = typer.Option(4096, "--shots", min=1),
    seed: Optional[int] = typer.Option(None, "--seed"),
) -> None:
    """Compile, schedule, and compare one circuit across virtual processors."""
    try:
        circuit = load_circuit_spec(circuit_path)
        candidates = [ProcessorConfig.load(path) for path in processor]
        report = compare_processor_designs(
            circuit, candidates, output_path=output, shots=shots, seed=seed
        )
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        typer.secho(f"Comparison failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@workload_app.command("sensitivity")
def workload_sensitivity(
    circuit_path: str = typer.Argument(..., help="Versioned JSON logical circuit"),
    processor_path: str = typer.Option(..., "--processor", help="Processor YAML configuration"),
    sweep_path: str = typer.Option(..., "--sweeps", help="JSON map of device parameters to values"),
    output: str = typer.Option("results/sensitivity.json", "--output"),
    shots: int = typer.Option(4096, "--shots", min=1),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run explicit one-at-a-time parameter sweeps through compilation and simulation."""
    try:
        with Path(sweep_path).open("r", encoding="utf-8") as handle:
            sweeps = json.load(handle)
        if not isinstance(sweeps, dict) or any(
            not isinstance(values, list) for values in sweeps.values()
        ):
            raise ValueError("Sweep JSON must map parameter strings to arrays of numeric values")
        circuit = load_circuit_spec(circuit_path)
        cfg = ProcessorConfig.load(processor_path)
        report = analyze_processor_sensitivity(
            circuit, cfg, sweeps, output_path=output, shots=shots, seed=seed
        )
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        typer.secho(f"Sensitivity analysis failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@circuit_app.command("validate")
def circuit_validate(
    path: str = typer.Argument(..., help="Path to JSON circuit specification file"),
    processor: Optional[str] = typer.Option(
        None, "--processor", help="Optional processor YAML configuration to validate against"
    ),
) -> None:
    """Load and validate a versioned JSON circuit specification."""
    try:
        spec = load_circuit_spec(path)
        if processor is not None:
            from ..processor import ProcessorService
            from ..quantum.circuit_io import circuit_spec_to_gate_ops

            svc = ProcessorService.from_yaml(processor)
            ops = circuit_spec_to_gate_ops(spec)
            svc.validate(ops, n_qubits=spec.n_qubits)
    except Exception as exc:
        typer.secho(f"Validation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Circuit valid: {spec.name} (schema_version={spec.schema_version})")
    typer.echo(f"  Qubits:      {spec.n_qubits}")
    typer.echo(f"  Operations:  {len(spec.operations)}")
    if processor is not None:
        typer.echo(f"  Processor:   validated against {processor}")


@circuit_app.command("compile")
def circuit_compile(
    circuit_path: str = typer.Argument(..., help="Versioned JSON logical circuit"),
    processor_path: str = typer.Option(..., "--processor", help="Processor YAML configuration"),
    output: str = typer.Option("results/compiled-circuit.json", "--output"),
) -> None:
    """Route, schedule, equivalence-check, and export a circuit for one processor."""
    try:
        spec = load_circuit_spec(circuit_path)
        config = ProcessorConfig.load(processor_path)
        logical_ops = circuit_spec_to_gate_ops(spec)
        compiled = compile_and_schedule(logical_ops, config, n_qubits=spec.n_qubits)
        equivalent = verify_compilation_equivalence(logical_ops, compiled, n_qubits=spec.n_qubits)
        if not equivalent:
            raise ValueError(
                "Routed circuit failed exhaustive basis-state equivalence verification"
            )
        report = {
            "schema_version": 1,
            "circuit": spec.model_dump(mode="json"),
            "processor": config.name,
            "processor_config_hash": config.hash(),
            "compiled_operations": [
                {"gate": op.name, "targets": list(op.targets), "params": list(op.params)}
                for op in compiled.operations
            ],
            "initial_layout": list(compiled.initial_layout),
            "logical_to_physical": list(compiled.logical_to_physical),
            "swap_count": compiled.swap_count,
            "original_gate_count": compiled.original_gate_count,
            "compiled_gate_count": compiled.compiled_gate_count,
            "single_qubit_gate_count": compiled.single_qubit_gate_count,
            "two_qubit_gate_count": compiled.two_qubit_gate_count,
            "added_gate_overhead": compiled.added_gate_overhead,
            "original_depth": compiled.original_depth,
            "compiled_depth": compiled.compiled_depth,
            "routing_strategy": compiled.routing_strategy,
            "schedule": [
                {
                    "gate": item.operation.name,
                    "targets": list(item.operation.targets),
                    "start_s": item.start_s,
                    "end_s": item.end_s,
                    "control_group": item.control_group,
                }
                for item in compiled.schedule
            ],
            "makespan_s": compiled.makespan_s,
            "equivalence_verified": True,
            "verification": "exhaustive computational-basis inputs up to global phase",
        }
        destination = Path(output).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        report["artifact_path"] = str(destination)
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        typer.secho(f"Compilation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@circuit_app.command("assess")
def circuit_assess(
    circuit_path: str = typer.Argument(..., help="Versioned JSON logical circuit"),
    processor_path: str = typer.Option(..., "--processor", help="Processor YAML configuration"),
    output: str = typer.Option("results/processor-assessment.json", "--output"),
    shots: int = typer.Option(4096, "--shots", min=1),
    seed: Optional[int] = typer.Option(None, "--seed"),
) -> None:
    """Compile, verify, schedule, simulate, analyze, and export for one processor."""
    try:
        spec = load_circuit_spec(circuit_path)
        config = ProcessorConfig.load(processor_path)
        report = assess_processor_design(spec, config, output_path=output, shots=shots, seed=seed)
    except (FileNotFoundError, ValueError, OSError, MemoryError, RuntimeError) as exc:
        typer.secho(f"Assessment failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@circuit_app.command("run")
def circuit_run(
    path: str = typer.Argument(..., help="Path to JSON circuit specification file"),
    backend: str = typer.Option("aer", "--backend", "-b", help="Backend: aer or reference"),
    shots: int = typer.Option(4096, "--shots", "-s", min=1, help="Number of measurement shots"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducibility"),
    processor: Optional[str] = typer.Option(
        None, "--processor", help="Path to processor YAML configuration"
    ),
    noise_profile: Optional[str] = typer.Option(
        None, "--noise-profile", help="Path to noise profile YAML configuration"
    ),
    device_noise: bool = typer.Option(
        False, "--device-noise", help="Derive heterogeneous noise from the processor model"
    ),
) -> None:
    """Execute a user-defined JSON circuit and save its experiment record."""
    try:
        spec = load_circuit_spec(path)
        record = run_circuit_spec(
            spec,
            backend=backend,
            shots=shots,
            seed=seed,
            processor=processor,
            noise_profile=noise_profile,
            device_noise=device_noise,
        )
    except (FileNotFoundError, ValueError, MemoryError, RuntimeError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    meta = record["metadata"]
    res = record["result"]
    typer.echo(f"Experiment ID: {meta['experiment_id']}")
    typer.echo(f"Circuit:       {meta['experiment']} (qubits={meta['n_qubits']})")
    typer.echo(f"Backend:       {meta['backend']} ({meta['simulator_method']})")
    typer.echo(f"Noise:         {'enabled' if meta.get('noise_enabled') else 'disabled'}")
    if res.get("counts") is not None:
        typer.echo(f"Counts:        {res['counts']}")
        typer.echo(f"Measured P:    {res['measured_probabilities']}")
    typer.echo(f"Saved to:      {record['artifact_path']}")


@experiment_app.command("run")
def experiment_run(
    name: str = typer.Argument(
        ...,
        help="Experiment name: superposition, bell-state, excited-state, ground-state, or ghz-3q",
    ),
    backend: str = typer.Option("aer", "--backend", "-b", help="Backend: aer or reference"),
    shots: int = typer.Option(4096, "--shots", "-s", min=1, help="Number of measurement shots"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducibility"),
    processor: Optional[str] = typer.Option(
        None, "--processor", help="Path to processor YAML configuration"
    ),
    noise_profile: Optional[str] = typer.Option(
        None, "--noise-profile", help="Path to noise profile YAML configuration"
    ),
    device_noise: bool = typer.Option(
        False, "--device-noise", help="Derive heterogeneous noise from the processor model"
    ),
) -> None:
    """Run a predefined quantum experiment and save its record."""
    try:
        record = run_experiment(
            name,
            backend=backend,
            shots=shots,
            seed=seed,
            processor=processor,
            noise_profile=noise_profile,
            device_noise=device_noise,
        )
    except (FileNotFoundError, ValueError, MemoryError, RuntimeError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    meta = record["metadata"]
    res = record["result"]
    typer.echo(f"Experiment ID: {meta['experiment_id']}")
    typer.echo(f"Experiment:    {meta['experiment']} (qubits={meta['n_qubits']})")
    if meta.get("processor_name"):
        typer.echo(
            f"Processor:     {meta['processor_name']} (hash={meta['processor_config_hash'][:12]})"
        )
    typer.echo(f"Backend:       {meta['backend']} ({meta['simulator_method']})")
    typer.echo(f"Noise:         {'enabled' if meta.get('noise_enabled') else 'disabled'}")
    typer.echo(f"Duration:      {meta['duration_seconds']:.4f} s")
    if res.get("counts") is not None:
        typer.echo(f"Counts:        {res['counts']}")
        typer.echo(f"Measured P:    {res['measured_probabilities']}")
    typer.echo(f"Theoretical P: {res['theoretical_probabilities']}")
    if "density_summary" in res:
        ds = res["density_summary"]
        typer.echo(
            f"Noisy State:   purity={ds['purity']:.6f}, "
            f"fidelity={ds.get('fidelity_vs_ideal', float('nan')):.6f}, "
            f"coherence_l1={ds['coherence_l1']:.6f}"
        )
    if "entanglement" in res:
        ent = res["entanglement"]
        if ent.get("available", True):
            typer.echo(
                f"Entanglement:  concurrence={ent['concurrence']:.6f}, "
                f"purity(q0)={ent['reduced_purity_q0']:.6f}, entangled={ent['is_entangled']}"
            )
        else:
            typer.echo(f"Entanglement:  unavailable ({ent.get('reason', 'mixed state')})")
    typer.echo(f"Saved to:      {record['artifact_path']}")


@experiment_app.command("list")
def experiment_list() -> None:
    """List recorded experiments from the local results directory."""
    records = list_experiments()
    if not records:
        typer.echo("No experiments recorded yet.")
        return
    for meta in records:
        typer.echo(
            f"{meta.get('experiment_id')} | {meta.get('timestamp')} | "
            f"{meta.get('experiment')} | backend={meta.get('backend')} | "
            f"noise={meta.get('noise_enabled', False)} | "
            f"shots={meta.get('shots')} | status={meta.get('status')}"
        )


@experiment_app.command("show")
def experiment_show(
    experiment_id: str = typer.Argument(..., help="Experiment UUID (or unique prefix)"),
) -> None:
    """Display the full JSON record for a stored experiment."""
    try:
        record = show_experiment(experiment_id)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(record, indent=2, sort_keys=True))


@experiment_app.command("replay")
def experiment_replay(
    experiment_id: str = typer.Argument(..., help="Experiment UUID (or unique prefix)"),
) -> None:
    """Reconstruct and replay a stored experiment, verifying hashes and outputs."""
    try:
        report = replay_experiment(experiment_id)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
