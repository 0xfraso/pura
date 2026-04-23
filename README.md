# pura — Text redaction for privacy

Detect and redact personally identifiable information (PII) from text — names, emails, phone numbers, addresses, dates, and secrets — using OpenAI's privacy-filter model via Hugging Face Transformers.

## Features

- Detects 8 types of PII: emails, phone numbers, names, addresses, URLs, dates, account numbers, and secrets
- Simple Python API for programmatic use
- Clean, plain text output by default
- Multiple input options: arguments, stdin, or files
- Multiple output formats: text or JSON
- CPU and GPU support (automatic detection)
- Runs locally - no data leaves your machine

## Supported Entity Types

| Entity | Description |
|--------|-------------|
| `ACCOUNT_NUMBER` | Bank accounts, credit cards, etc. |
| `PRIVATE_ADDRESS` | Physical street addresses |
| `PRIVATE_EMAIL` | Email addresses |
| `PRIVATE_PERSON` | Names of individuals |
| `PRIVATE_PHONE` | Phone numbers |
| `PRIVATE_URL` | URLs and web addresses |
| `PRIVATE_DATE` | Dates of birth, anniversaries, etc. |
| `SECRET` | API keys, passwords, tokens |

## Installation

### Prerequisites

- Python 3.10 or higher
- `torch` and `transformers` packages (installed automatically)
- Optional GPU runtime:
  - NVIDIA: a CUDA-capable PyTorch install
  - AMD: a ROCm-capable PyTorch install plus `rocminfo` for best diagnostics

For AMD ROCm, install a PyTorch wheel that matches your ROCm stack. The exact
command changes by platform and ROCm version; start from the selector at
<https://pytorch.org/get-started/locally/>. For example, PyTorch ROCm wheels are
usually installed from an index URL such as:

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
```

### Setup

```bash
# Clone or navigate to the project directory
cd pura

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install Pura and Python dependencies
pip install -e .

# Run the tool directly
pura "Your text with PII here"
```

## Docker

The Dockerfile supports CPU, NVIDIA CUDA, and AMD ROCm builds. CUDA and ROCm builds
require a matching PyTorch wheel index for the accelerator. Pura probes hardware at
runtime and falls back to CPU if the selected accelerator is visible but unusable.

### Build

```bash
# CPU (default)
docker build -t pura .

# NVIDIA CUDA
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 \
  --build-arg ACCELERATOR=cuda \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
  -t pura:cuda .

# AMD ROCm
docker build \
  --build-arg BASE_IMAGE=rocm/dev-ubuntu-22.04:6.2 \
  --build-arg ACCELERATOR=rocm \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.2 \
  -t pura:rocm .
```

### Run

```bash
# Start the server (defaults to --host 0.0.0.0 --port 8010)
docker run --rm -p 8010:8010 pura serve

# One-shot redaction
docker run --rm pura "Contact John at john@example.com"
```

For ROCm, choose a PyTorch wheel index matching your host driver/runtime.
Pura's automatic ROCm compatibility override still applies inside the container
when `rocminfo` reports a known compatible GPU architecture.

## Usage

### Command Line

| Command | Description |
| --- | --- |
| `pura "Contact John at john@example.com"` | Redact text passed as the first argument |
| `echo "Email me at jane@example.com" \| pura` | Read text from stdin |
| `pura --input-file document.txt` | Read text from a file |
| `pura -j "Call 555-1234"` | Output JSON with `original`, `redacted`, and `spans` |
| `pura -o result.txt "My SSN is 123-45-6789"` | Write redacted text to a file |
| `pura -s localhost:8010 "Contact John"` | Use running server's pre-loaded model |
| `pura serve` | Start the FastAPI server |

### Example Outputs

```bash
$ pura "Contact John at john@example.com"
Contact [PRIVATE_PERSON] at [PRIVATE_EMAIL]

$ pura -j "Contact John at john@example.com"
{
  "original": "Contact John at john@example.com",
  "redacted": "Contact [PRIVATE_PERSON] at [PRIVATE_EMAIL]",
  "spans": [...]
}
```

### Python API

```python
from pura import PrivacyFilter

# Initialize the filter
pf = PrivacyFilter()

# Detect PII in text
text = "Contact John at john@example.com"
spans = pf.detect_pii(text)
# Returns: [{'entity_group': 'private_person', 'word': 'John', ...}, ...]

# Redact PII from text
redacted = pf.redact_text(text)
# Returns: "Contact [PRIVATE_PERSON] at [PRIVATE_EMAIL]"

print(redacted)
# Output: Contact [PRIVATE_PERSON] at [PRIVATE_EMAIL]
```

### Available Entity Types

```python
from pura import PrivacyFilter

pf = PrivacyFilter()
print(pf.get_entity_types())
# ['account_number', 'private_address', 'private_email', 'private_person',
#  'private_phone', 'private_url', 'private_date', 'secret']
```

## Examples

### Multiple PII Types

```python
from pura import PrivacyFilter

pf = PrivacyFilter()

text = """Meeting with Dr. Smith on 2024-01-15 at 123 Main Street.
Contact: smith@clinic.com or 555-0123.
API Key: sk-test-12345"""

redacted = pf.redact_text(text)
print(redacted)
```

Output:
```
Meeting with [PRIVATE_PERSON] on [PRIVATE_DATE] at [PRIVATE_ADDRESS].
Contact: [PRIVATE_EMAIL] or [PRIVATE_PHONE].
API Key: [SECRET]
```

### No PII Detected

```python
from pura import PrivacyFilter

pf = PrivacyFilter()

text = "This is a normal sentence with no sensitive data."
redacted = pf.redact_text(text)

print(redacted)
# Output: This is a normal sentence with no sensitive data.
```

## Remote Server Workflow

Deploy the server on a GPU machine and use the CLI from anywhere. This avoids loading the model on every call.


```bash
# On the GPU server machine
pura serve --host 0.0.0.0 --port 8010

# On any client machine
pura -s gpu-server:8010 "Contact John at john@example.com"

# Works with all CLI options
pura -s gpu-server:8010 -i input.txt -o output.txt
pura -s https://api.example.com -j "Secret: sk-12345"
```

The CLI proxies requests to the server's `/scan` endpoint, so response format and options are identical to local mode.

## API

Run the FastAPI server with:

```bash
pura serve
```

| Endpoint | Description |
| --- | --- |
| `GET /` | Health check |
| `POST /scan` | Returns the original text, redacted text, and detected spans |
| `POST /redact` | Returns plain redacted text only |

Example:

```bash
# Scan text via API (returns JSON with spans)
curl -X POST http://localhost:8010/scan \
  -H 'Content-Type: application/json' \
  -d '{"text":"Contact John at john@example.com"}'

# Redact text via API (returns plain text only)
curl -X POST http://localhost:8010/redact \
  -H 'Content-Type: application/json' \
  -d '{"text":"Contact John at john@example.com"}'
```

## Running Tests

```bash
# Install pytest if needed
pip install pytest

# Run the test suite
pytest tests/ -v
```

## Hardware Requirements

- **CPU**: Works on any modern CPU (inference may be slower)
- **NVIDIA GPU**: Supported through CUDA-enabled PyTorch builds.
- **AMD GPU**: Supported through ROCm-enabled PyTorch builds.
- **RAM/VRAM**: ~2GB for model loading.

Pura chooses the device automatically. It does **not** trust
`torch.cuda.is_available()` by itself; it runs a tiny tensor operation first. If
the accelerator is visible but unusable, Pura falls back to CPU instead of
crashing during inference.

### AMD ROCm notes

PyTorch uses the `cuda` device string for both CUDA and ROCm, so ROCm devices may
appear internally as `cuda`. Pura reports the backend separately as `rocm` in
`get_device_info()`.

Some ROCm wheels lag behind AMD GPU ISA names. For example, Radeon 780M / Phoenix
APUs report `gfx1103`, while some PyTorch ROCm wheels only ship compatible
`gfx1100` kernels. Pura detects this case with `rocminfo` and automatically sets:

```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0
```

only when all of these are true:

1. ROCm reports a known compatible GPU such as `gfx1103`.
2. The installed PyTorch build lacks native `gfx1103` kernels.
3. The installed PyTorch build includes the compatible `gfx1100` target.

You can override Pura's behavior manually:

```bash
# Force your own ROCm compatibility target
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# Disable Pura's automatic ROCm compatibility override
export PURA_DISABLE_ROCM_GFX_OVERRIDE=1
```

For the best long-term result, prefer a PyTorch ROCm build that natively supports
your GPU architecture. The automatic override is a compatibility bridge, not a
replacement for native wheel support.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `TRANSFORMERS_NO_ADVISORY_WARNINGS` | `1` | Suppress advisory warnings from the Transformers library |
| `TOKENIZERS_PARALLELISM` | `false` | Disable parallelism warning from the tokenizers library |
| `HSA_OVERRIDE_GFX_VERSION` | — | Override AMD GPU architecture target for ROCm compatibility |
| `PURA_DISABLE_ROCM_GFX_OVERRIDE` | — | Set to `1` to disable Pura's automatic ROCm architecture override |

These are set automatically by the CLI to keep output clean. The Transformers
verbosity level is also set to `WARNING` at startup, so only errors and warnings
are shown.

## Notes

- The model is optimized for English text
- Detection accuracy may vary for non-standard formats or non-English text
- The model has a 128k context window but processing longer texts chunk-by-chunk is recommended for performance

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

This project uses the OpenAI privacy-filter model, which is available under the OpenAI license. Please refer to the model's Hugging Face page for details.

## References

- [OpenAI Privacy Filter Model](https://huggingface.co/openai/privacy-filter)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
