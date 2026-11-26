"""Command-line interface for Q-Plastic VQP 0.1."""

from __future__ import annotations

import json
import platform
import sys
from typing import Optional

import typer

from ..backends.aer_backend import execute_circuit
from ..backends.reference_backend import execute_reference
from ..core.resource_limits import _available_ram_bytes, estimate_memory
from ..experiments.definitions import bell_state_circuit
from ..experiments.runner import list_experiments, run_experiment, show_experiment
from ..quantum.states import state_equal

app = typer.Typer(
    name="qplastic",
    help="Q-Plastic VQP 0.1 — Local Virtual Quantum Processor CLI",
    no_args_is_help=True,
)
experiment_app = typer.Typer(
    help="Run, list, and inspect quantum simulation experiments.",
    no_args_is_help=True,
)
app.add_typer(experiment_app, name="experiment")


@app.command()
def doctor() -> None:
    """Inspect local environment, dependencies, memory limits, and run a 2-qubit self-check."""
    import importlib.metadata

    typer.echo("=== Q-Plastic Doctor ===")
    typer.echo(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    typer.echo(f"Python: {platform.python_version()} ({sys.executable})")

    for pkg in ("qplastic", "qiskit", "qiskit-aer", "numpy", "scipy", "typer"):
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "NOT INSTALLED"
        typer.echo(f"  {pkg}: {ver}")

    avail_mib = _available_ram_bytes() / (1024**2)
    req_2q = estimate_memory(2, "statevector")
    typer.echo(f"Available RAM: {avail_mib:.1f} MiB")
    typer.echo(f"2-qubit statevector memory estimate: {req_2q} bytes")

    # Quick mathematical self-check: Bell state Aer vs NumPy reference
    ops = bell_state_circuit()
    ref_sv = execute_reference(ops, 2)
    counts, aer_sv = execute_circuit(ops, 2, shots=256, seed=42)
    ok = state_equal(ref_sv, aer_sv) and sum(counts.values()) == 256
    typer.echo(f"2-qubit Bell-state self-check (Aer vs NumPy): {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise typer.Exit(code=1)


@experiment_app.command("run")
def experiment_run(
    name: str = typer.Argument(..., help="Experiment name: superposition or bell-state"),
    backend: str = typer.Option("aer", "--backend", "-b", help="Backend: aer or reference"),
    shots: int = typer.Option(4096, "--shots", "-s", min=1, help="Number of measurement shots"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Run a predefined quantum experiment and save its record."""
    try:
        record = run_experiment(name, backend=backend, shots=shots, seed=seed)
    except (ValueError, MemoryError, RuntimeError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    meta = record["metadata"]
    res = record["result"]
    typer.echo(f"Experiment ID: {meta['experiment_id']}")
    typer.echo(f"Experiment:    {meta['experiment']} (qubits={meta['n_qubits']})")
    typer.echo(f"Backend:       {meta['backend']} ({meta['simulator_method']})")
    typer.echo(f"Duration:      {meta['duration_seconds']:.4f} s")
    if res.get("counts") is not None:
        typer.echo(f"Counts:        {res['counts']}")
        typer.echo(f"Measured P:    {res['measured_probabilities']}")
    typer.echo(f"Theoretical P: {res['theoretical_probabilities']}")
    if "entanglement" in res:
        ent = res["entanglement"]
        typer.echo(
            f"Entanglement:  concurrence={ent['concurrence']:.6f}, "
            f"purity(q0)={ent['reduced_purity_q0']:.6f}, entangled={ent['is_entangled']}"
        )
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
