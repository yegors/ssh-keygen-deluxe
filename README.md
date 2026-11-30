# SSH Key Generator

A high-performance SSH Ed25519 key generator that searches for keys containing a specific sequence in their public key. Available in both **Rust** and **Go** implementations with the same command-line interface. The Rust version can also search on an NVIDIA GPU.

## What It Does

The tool generates Ed25519 key pairs until it finds one whose public key text contains your target sequence, then writes the pair in OpenSSH format. Both implementations use every CPU thread; the Rust version uses an NVIDIA GPU instead when one is available.

## Performance

Measured on a Ryzen 9 9950X3D (16 cores, 32 threads) with an RTX 5090 on Windows 11, and on an Ubuntu workstation with four RTX PRO 6000 Blackwell Max-Q cards:

| Implementation | Keys per second |
|---|---|
| 🦀 Rust on 4x RTX PRO 6000 Max-Q (300 W each) | ~840,000,000 |
| 🦀 Rust on the GPU (RTX 5090, 600 W) | ~255,000,000 |
| 🦀 Rust on 1x RTX PRO 6000 Max-Q (300 W) | ~213,000,000 |
| 🦀 Rust on the CPU (`NATIVE=1` build) | ~2,000,000 |
| 🐹 Go | ~1,900,000 |
| 🦀 Rust on the CPU (portable build) | ~1,800,000 |

Four cards ran 3.95 times as fast as one: each card searches independently, so speed scales almost perfectly with the number of GPUs.

Average time to find a case-sensitive target:

| Target length | 4x RTX PRO 6000 Max-Q | RTX 5090 | CPU (Rust, 32 threads) |
|---|---|---|---|
| 6 characters | ~2 seconds | ~7 seconds | ~17 minutes |
| 7 characters | ~2.5 minutes | ~8 minutes | ~18 hours |
| 8 characters | ~2.6 hours | ~8.5 hours | ~50 days |
| 9 characters | ~7 days | ~23 days | ~9 years |

These are averages: the search is random, so any single run can take several times longer or much less.

Almost all of the time goes into one elliptic-curve multiplication per candidate, which OpenSSH's key format makes unavoidable (the private key is stored as a seed, so candidates cannot be stepped incrementally). The Go version and the GPU kernel share one field inversion across each batch of candidates; the Rust CPU path derives each key with stock `ed25519-dalek`.

A GPU search runs every card it uses at full power (about 600 W on an RTX 5090, 300 W on an RTX PRO 6000 Max-Q) for as long as it lasts.

## Requirements

### Rust Implementation
```bash
# Linux / macOS
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```
```powershell
# Windows: rustup also needs the MSVC C++ build tools, which its installer offers to set up
winget install --id Rustlang.Rustup --exact
```
Open a new terminal afterwards so `cargo` is on your `PATH`.

### Go Implementation
```bash
# Install Go 1.24 or later: https://go.dev/dl/
```
```powershell
# Windows
winget install --id GoLang.Go --exact
```

### GPU search (optional)
- An NVIDIA GPU of the GTX 10-series or newer (compute capability 6.1+)
- An NVIDIA driver that supports CUDA 12.0 or newer
- About 2 GB of free memory on each GPU used (mostly per-thread scratch space that CUDA reserves for every thread the card can run at once). A card that is busy with something else, such as a loaded model, fails with `out of memory`
- Nothing else: the CUDA toolkit is **not** needed to build or run. The GPU code ships as PTX inside the binary and the driver compiles it for your card on first use.

Without a usable GPU the tool searches on the CPU automatically. With several GPUs it uses all of them; each card runs its own search on independent random seeds, so speed scales with the number of cards.

## Building

### Quick Build (Linux, macOS, or Git Bash on Windows)
```bash
./build-rust.sh
./build-go.sh

# Rust, tuned for this machine's CPU (about 10% faster, not portable)
NATIVE=1 ./build-rust.sh
```

### Windows (PowerShell)
The build scripts need bash; on Windows they run from Git Bash. Without it, build from the repository root in PowerShell:
```powershell
cargo build --release --manifest-path src-rust\Cargo.toml --target-dir dist\target
Copy-Item dist\target\release\ssh-keygen.exe dist\ssh-keygen-rust.exe
go -C src-go build -trimpath -ldflags="-s -w" -o ..\dist\ssh-keygen-go.exe .
```
Either way the binaries end up in `dist\` as `ssh-keygen-rust.exe` and `ssh-keygen-go.exe`.

### Cross-Platform Building
```bash
# Example: Build for Linux ARM64
./build-rust.sh linux/arm64
./build-go.sh linux/arm64

# Supported architectures:
# linux/amd64, linux/arm64, darwin/amd64, darwin/arm64, windows/amd64
```

### CPU-only Rust build
```bash
cd src-rust && cargo build --release --no-default-features
```
```powershell
cargo build --release --no-default-features --manifest-path src-rust\Cargo.toml --target-dir dist\target-cpu
```

### Tests
GPU tests are skipped when no GPU is present; setting `REQUIRE_GPU=1` makes a missing GPU a failure instead. The soak test checks about 33 million GPU-derived keys against `ed25519-dalek` and takes about half a minute on an RTX 5090.

```bash
cd src-go && go test ./... && cd ..
cd src-rust && cargo test --release
REQUIRE_GPU=1 cargo test --release
REQUIRE_GPU=1 cargo test --release soak -- --ignored --nocapture
```
```powershell
# From the repository root
go -C src-go test ./...
cargo test --release --manifest-path src-rust\Cargo.toml --target-dir dist\target
$env:REQUIRE_GPU = "1"
cargo test --release --manifest-path src-rust\Cargo.toml --target-dir dist\target
cargo test --release --manifest-path src-rust\Cargo.toml --target-dir dist\target soak -- --ignored --nocapture
Remove-Item Env:REQUIRE_GPU
```

### Changing the GPU kernel
The kernel source is `src-rust/gpu/vanity.cu`; the build embeds the generated `src-rust/gpu/vanity.ptx`. After editing the kernel, regenerate the PTX (needs the CUDA toolkit and, on Windows, the MSVC build tools):
```powershell
powershell -ExecutionPolicy Bypass -File src-rust\gpu\build-ptx.ps1
```
A unit test fails if the PTX was not regenerated after a change to the kernel. The curve and SHA-512 constants in the kernel come from `src-rust/gpu/consts.py`, which checks them against Python's `hashlib` and the RFC 8032 base point.

## Usage

```bash
# Basic usage (case-sensitive)
./dist/ssh-keygen-rust hello
./dist/ssh-keygen-go hello

# Case-insensitive search
./dist/ssh-keygen-rust --ci hello

# Encrypt the private key with a passphrase, write to a chosen path
./dist/ssh-keygen-go -p -o ~/.ssh/id_vanity hello
```
```powershell
# Windows (PowerShell)
.\dist\ssh-keygen-rust.exe hello
.\dist\ssh-keygen-rust.exe --ci --device gpu hello
.\dist\ssh-keygen-go.exe -p -o $HOME\.ssh\id_vanity hello
```

| Option | Meaning |
|---|---|
| `--ci` | Case-insensitive search |
| `-o`, `--output PATH` | Private key file (default `id_ed25519`); the public key goes to `PATH.pub` |
| `-f`, `--force` | Overwrite existing key files |
| `-p`, `--passphrase` | Prompt for a passphrase (no echo) and encrypt the private key |
| `-j`, `--threads N` | Number of worker threads for the CPU search (default: all CPU threads) |
| `-d`, `--device DEVICE` | Rust only: `auto` (default) uses NVIDIA GPUs if any pass the self-test, else the CPU; `gpu` fails instead of falling back; `cpu` never uses the GPU |
| `--gpus LIST` | Rust only: which GPUs to use, numbered as `nvidia-smi` shows them, e.g. `0` or `0,2` (default: all). With the default, a GPU that fails its self-test is skipped with a warning; a GPU named here must work |

The target may only contain base64 characters (`A-Z a-z 0-9 + /`) and is matched against the 43 characters of the public key that actually depend on the key. The fixed `AAAAC3NzaC1lZDI1NTE5AAAAI` header never counts as a match.

## Output

```
Searching for ed25519 key containing: Yeg (case-sensitive)
Using GPU 0 (NVIDIA GeForce RTX 5090); expect about 6394 attempts on average

Match found after 16604 attempts!
Keys written to id_ed25519 and id_ed25519.pub
Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBj+K9CijOy1PGjumO5hrdYegjSmbD6F1xKDIt6h4M5d
Fingerprint: SHA256:CGZoeiiig1PqfHI3fXIcCMT5N7rdc/Wx1lN1qVv3YCQ
Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f id_ed25519
```

Longer searches show a live progress line:

```
Attempts: 60674539520 | Rate: 260.2M/s | Avg: 259.8M/s | Elapsed: 3m53s | ETA: ~7m38s avg (40% chance by now)
```

Every key is an independent try, so the expected time *remaining* never shrinks and a countdown would mislead. The ETA is instead the average total time at the current speed, and the percentage is the chance that a match would have turned up by now. When output is not a terminal (a log file or CI job), progress is printed as one line every 10 seconds instead of a redrawn line.

## Security

- **Randomness:** every candidate key gets its own 256-bit seed from the operating system's CSPRNG. Selecting keys by their public text does not weaken them.
- **No silent overwrite:** the tool refuses to start if the output files exist, unless `-f` is given.
- **File permissions:** the private key is created readable by the current user only, atomically at creation. On Linux and macOS that is mode 600; on Windows it is an access list limited to the current user, SYSTEM and Administrators, with inheritance from the folder turned off.
- **Passphrase:** with `-p` the private key is encrypted the way `ssh-keygen` does it (bcrypt KDF, AES-256-CTR). Without it the key is stored unencrypted and the tool says so. When stdin is not a terminal, the passphrase is read as one line from stdin; a leading byte-order mark, which Windows PowerShell 5.1 adds to piped text, is ignored. Windows PowerShell 5.1 can also replace non-ASCII characters in piped text with `?`, so on Windows prefer the interactive prompt or an ASCII passphrase.
- **GPU randomness:** on the GPU, seeds are ChaCha20 keystream under a fresh 256-bit key drawn from the operating system's CSPRNG for every kernel launch (the same construction operating systems use for their own random generators), so no seed is ever produced twice.
- **GPU results are re-checked on the CPU:** the GPU only reports which ChaCha20 block matched. The tool recomputes that seed with the audited `chacha20` crate, derives the key with `ed25519-dalek` and re-tests the pattern; a key that fails any of these is never saved. Before searching, a self-test compares the GPU with the CPU on the RFC 8032 test key, random seeds, ChaCha20 output and a full batch of the search kernel, and the GPU is not used if anything differs.
- **GPU side channels:** the GPU's table lookups depend on secret key bytes, so unlike the CPU path they are not constant-time. That only matters if an attacker can run code on the same GPU while you search; use `--device cpu` if that is a concern. The ChaCha20 key is wiped from GPU memory after the search, but per-thread scratch memory on the GPU is not.
- **A vanity pattern is not authentication.** Anyone can generate another key with the same pattern at the same cost, so always verify the full fingerprint.

## Notes

- Each extra character makes the search about 64 times longer (about 32 times for a letter with `--ci`). The tool prints the expected number of attempts before it starts.
- Generated keys are standard OpenSSH Ed25519 keys.
- If the destination becomes unwritable during a long search, the key is saved beside it as `<output>.recovered-<timestamp>` instead of being lost.
