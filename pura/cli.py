"""
Pura CLI - Detect and redact PII from text.
"""

import json
import sys
from typing import Optional

import click
from rich.console import Console

from pura import __version__, format_spans
from pura.redactor import PrivacyFilter, merge_spans, redact_spans


def _suppress_transformers_noise():
    """Silence transformers library stdout noise before any model loading."""
    import os
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        from transformers.utils.logging import disable_progress_bar, set_verbosity_warning
        disable_progress_bar()
        set_verbosity_warning()
    except Exception:
        pass


_suppress_transformers_noise()


console = Console()


class PuraGroup(click.Group):
    """Click group that treats unknown first arguments as text to redact."""

    def invoke(self, ctx):
        if ctx._protected_args:
            first_arg = ctx._protected_args[0]
            if self.get_command(ctx, first_arg) is None and not first_arg.startswith("-"):
                ctx.args = [*ctx._protected_args, *ctx.args]
                ctx._protected_args = []
        return super().invoke(ctx)


@click.group(
    cls=PuraGroup,
    invoke_without_command=True,
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@click.option("--json", "-j", is_flag=True, help="Output results as JSON.")
@click.option("--output", "-o", type=click.Path(), help="Write output to a file instead of stdout.")
@click.option("--input-file", "-i", type=click.File("r"), help="Read text from a file instead of argument or stdin.")
@click.option("--server", "-s", "server_url", help="Use running server's model instead of loading locally.")
@click.version_option(version=__version__, prog_name="pura")
@click.pass_context
def cli(ctx, json: bool, output: Optional[str], input_file, server_url):
    """Pura - Detect and redact PII from text."""
    if ctx.invoked_subcommand is not None:
        return
    text = " ".join(ctx.args) if ctx.args else None
    _run_redaction(text, input_file, output, json, emit_device_info=False, server_url=server_url)


@cli.command("serve")
@click.option("--host", "-h", default="0.0.0.0", help="Host to bind the server to.")
@click.option("--port", "-p", default=8010, type=int, help="Port to bind the server to.")
@click.option("--workers", "-w", default=1, type=int, help="Number of worker processes. Keep low to avoid loading multiple model copies.")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development.")
def serve(host: str, port: int, workers: int, reload: bool):
    """Start the Pura API server."""
    import uvicorn

    console.print(f"[bold green]Starting Pura API server...[/bold green]")
    console.print(f"  Host: {host}")
    console.print(f"  Port: {port}")
    console.print(f"  Workers: {workers}")
    console.print(f"\nAPI Endpoints:")
    console.print(f"  GET  /            - Health check")
    console.print(f"  POST /scan        - Scan single text")
    console.print(f"  POST /redact      - Return plain redacted text")
    console.print(f"\nModel: openai/privacy-filter (loaded at startup)")
    console.print()

    uvicorn.run("pura.server:app", host=host, port=port, workers=workers, reload=reload)


def format_json_output(text: str, redacted: str, spans: list[dict]) -> str:
    return json.dumps({"original": text, "redacted": redacted, "spans": format_spans(spans)}, indent=2)


def _read_text_input(text: Optional[str], input_file) -> str:
    if input_file:
        return input_file.read().strip()
    if text is None:
        if sys.stdin.isatty():
            click.echo(click.get_current_context().get_help())
            click.echo("\nError: No text provided. Pass text as argument, use --input-file, or pipe to stdin.")
            sys.exit(1)
        return sys.stdin.read().strip()
    return text


def _run_redaction(text: Optional[str], input_file, output: Optional[str], json_output: bool, *, emit_device_info: bool = False, server_url: Optional[str] = None):
    text = _read_text_input(text, input_file)

    if not text:
        click.echo("Error: Empty text provided.", err=True)
        sys.exit(1)

    if server_url:
        _run_redaction_via_server(text, server_url, output, json_output)
        return

    try:
        pf = PrivacyFilter()
        if emit_device_info:
            device_info = pf.device_info
            device_type = device_info["type"].upper()
            backend = device_info.get("backend", device_info["type"]).upper()
            if device_type == "CUDA":
                console.print(f"[dim]Using device: {backend} ({device_info['name']})[/dim]")
            else:
                reason = device_info.get("reason")
                suffix = f" - {reason}" if reason else ""
                console.print(f"[dim]Using device: {device_type}{suffix}[/dim]")

        merged_spans = merge_spans(pf.detect_pii(text))
        redacted = redact_spans(text, merged_spans)

        if json_output:
            result = format_json_output(text, redacted, merged_spans)
            if output:
                with open(output, "w") as f:
                    f.write(result + "\n")
            else:
                click.echo(result)
        else:
            if output:
                with open(output, "w") as f:
                    f.write(redacted + "\n")
            else:
                click.echo(redacted)

    except (KeyboardInterrupt, OSError):
        sys.exit(130)
    except click.Abort:
        raise
    except OSError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


def _run_redaction_via_server(text: str, server_url: str, output: Optional[str], json_output: bool):
    """Proxy redaction request to a running server."""
    import urllib.request
    import urllib.error

    # Normalize server URL
    if not server_url.startswith(("http://", "https://")):
        server_url = f"http://{server_url}"
    scan_url = f"{server_url.rstrip('/')}/scan"

    try:
        req = urllib.request.Request(
            scan_url,
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        click.echo(f"Error: Could not connect to server at {server_url}: {e.reason}", err=True)
        sys.exit(1)
    except json.JSONDecodeError:
        click.echo(f"Error: Invalid response from server", err=True)
        sys.exit(1)

    redacted = result["redacted"]
    if json_output:
        output_str = format_json_output(result["original"], redacted, result["spans"])
    else:
        output_str = redacted

    if output:
        with open(output, "w") as f:
            f.write(output_str + "\n")
    else:
        click.echo(output_str)


def cli_main():
    cli()


if __name__ == "__main__":
    cli_main()
