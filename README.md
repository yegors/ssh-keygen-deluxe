# SSH Key Generator

A high-performance SSH key generator that searches for keys containing a specific sequence in their public key. It makes Ed25519 keys and the post-quantum `ssh-mldsa44-ed25519` keys that OpenSSH 10.6 added. Available in both **Rust** and **Go** implementations with the same command-line interface. The Rust version can also search on an NVIDIA GPU, or on the GPU of a Mac with Apple silicon.

## What It Does

The tool generates key pairs until it finds one whose public key text contains your target sequence, then writes the pair in OpenSSH format. Both implementations use every CPU thread. The Rust version uses the GPU instead when one is available: NVIDIA GPUs through CUDA on Linux and Windows, and Apple GPUs through Metal on macOS.

## Key Types

| `-t` | Key | Works with | Searched text |
|---|---|---|---|
| `ed25519` (default) | Ed25519 | Any OpenSSH from the last decade | All 43 characters that depend on the key |
| `mldsa44-ed25519` | ML-DSA-44 and Ed25519 used together (`ssh-mldsa44-ed25519`) | OpenSSH 10.6 or newer, on both client and server | The first 42 characters after the fixed header |

An `ssh-mldsa44-ed25519` key is a hybrid: a signature is only accepted if both its ML-DSA-44 half (FIPS 204, post-quantum) and its Ed25519 half verify, so the key stays safe as long as either algorithm does. Ed25519 on its own is not safe against a large quantum computer, and there is now public guidance to move off 256-bit elliptic curves sooner than planned; see [What to Make of the NSA Advisory](https://words.filippo.io/nsa-advisory/) for background.

The public key of this type is 1828 characters long. It starts with a fixed 36-character header (`AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA`), and the tool searches the 42 characters that follow it. Those characters encode the first 32 bytes of the ML-DSA public key, which are a plain hash of the private seed, so a candidate costs one hash instead of a key generation. The other 1750 characters are not searched.

## Performance

Measured on a Ryzen 9 9950X3D (16 cores, 32 threads) with an RTX 5090 on Windows 11, on an Ubuntu workstation with four RTX PRO 6000 Blackwell Max-Q cards, and on a MacBook Pro with an M5 Max (18 CPU cores, 40 GPU cores) on macOS 27:

| Implementation | Keys per second |
|---|---|
| 🦀 Rust on 4x RTX PRO 6000 Max-Q (300 W each) | ~840,000,000 |
| 🦀 Rust on the GPU (RTX 5090, 600 W) | ~255,000,000 |
| 🦀 Rust on 1x RTX PRO 6000 Max-Q (300 W) | ~213,000,000 |
| 🦀 Rust on the GPU (M5 Max, 40 cores) | ~33,000,000 |
| 🦀 Rust on the CPU (`NATIVE=1` build) | ~2,000,000 |
| 🐹 Go | ~1,900,000 |
| 🦀 Rust on the CPU (portable build) | ~1,800,000 |
| 🦀 Rust on the CPU (M5 Max, 18 threads) | ~1,700,000 |

Four cards ran 3.95 times as fast as one: each card searches independently, so speed scales almost perfectly with the number of GPUs.

The M5 Max rate is the average over one minute. In a laptop, the GPU slows down when the laptop gets hot: after several minutes at full load, expect up to a quarter less.

Average time to find a case-sensitive Ed25519 target:

| Target length | 4x RTX PRO 6000 Max-Q | RTX 5090 | M5 Max | CPU (Rust, 32 threads) |
|---|---|---|---|---|
| 6 characters | ~2 seconds | ~7 seconds | ~1 minute | ~17 minutes |
| 7 characters | ~2.5 minutes | ~8 minutes | ~1 hour | ~18 hours |
| 8 characters | ~2.6 hours | ~8.5 hours | ~2.7 days | ~50 days |
| 9 characters | ~7 days | ~23 days | ~6 months | ~9 years |

These are averages: the search is random, so any single run can take several times longer or much less.

Almost all of the time goes into one elliptic-curve multiplication per candidate, which OpenSSH's key format makes unavoidable (the private key is stored as a seed, so candidates cannot be stepped incrementally). The Go version and the GPU kernels share one field inversion across each batch of candidates; the Rust CPU path derives each key with stock `ed25519-dalek`. The Metal kernel also uses a larger precomputed table than the CUDA kernel (about 820 MB instead of 1 MB), so each key needs 12 point additions instead of 32. On the M5 Max, that made the search 1.9 times as fast.

### Post-quantum keys (`-t mldsa44-ed25519`)

Measured on the Ryzen 9 9950X3D and RTX 5090 machine (portable builds) and on the M5 Max MacBook Pro; the four-card workstation has not been measured for this key type. The M5 Max GPU rate is the average over one minute: it starts near 540 million and settles near 430 million as the laptop gets hot.

| Implementation | Keys per second | Compared with Ed25519 |
|---|---|---|
| 🦀 Rust on the GPU (RTX 5090, 600 W) | ~5,500,000,000 | 21 times faster |
| 🦀 Rust on the GPU (M5 Max, 40 cores) | ~450,000,000 | 14 times faster |
| 🦀 Rust on the CPU | ~69,000,000 | 38 times faster |
| 🦀 Rust on the CPU (M5 Max, 18 threads) | ~10,000,000 | 6 times faster |
| 🐹 Go | ~67,000,000 | 35 times faster |

Average time to find a case-sensitive target:

| Target length | RTX 5090 | M5 Max | CPU (Rust, 32 threads) |
|---|---|---|---|
| 6 characters | under a second | ~4 seconds | ~27 seconds |
| 7 characters | ~22 seconds | ~4.5 minutes | ~30 minutes |
| 8 characters | ~24 minutes | ~5 hours | ~32 hours |
| 9 characters | ~27 hours | ~14 days | ~89 days |
| 10 characters | ~73 days | ~2.5 years | ~16 years |

The search is this much faster because a candidate costs one Keccak permutation (the hash that gives the first 32 bytes of the ML-DSA public key) instead of an elliptic-curve multiplication. The full ML-DSA key is generated only once, for the seed that matched.

A GPU search runs every card it uses at full power (about 600 W on an RTX 5090, 300 W on an RTX PRO 6000 Max-Q) for as long as it lasts. On a Mac, it keeps the GPU busy, so other apps that use the GPU run slower during the search.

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
# Install Go 1.25 or later: https://go.dev/dl/
```
```powershell
# Windows
winget install --id GoLang.Go --exact
```

### GPU search on Linux and Windows (optional)
- An NVIDIA GPU of the GTX 10-series or newer (compute capability 6.1+)
- An NVIDIA driver that supports CUDA 12.0 or newer
- About 2 GB of free memory on each GPU used (mostly per-thread scratch space that CUDA reserves for every thread the card can run at once). A card that is busy with something else, such as a loaded model, fails with `out of memory`
- Nothing else: the CUDA toolkit is **not** needed to build or run. The GPU code ships as PTX inside the binary and the driver compiles it for your card on first use.

### GPU search on macOS (optional)
- A Mac with Apple silicon. The Metal code was tested on an M5 Max with macOS 27.
- Free memory while the search runs: about 1.7 GB for Ed25519 keys (about 820 MB for the precomputed table, and about as much again that macOS reserves as scratch space for the GPU threads), and about 0.2 GB for post-quantum keys, whose search needs no table. This memory stays in RAM until the search ends.
- Nothing else: Xcode is **not** needed to build or run. The GPU code ships as source inside the binary, and macOS compiles it when the tool opens the GPU. The first run after a new build takes a few seconds longer for this compilation. macOS keeps the result for later runs.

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
GPU tests are skipped when no GPU is present; setting `REQUIRE_GPU=1` makes a missing GPU a failure instead. The soak tests check about 33 million GPU-derived Ed25519 keys against `ed25519-dalek` and about 67 million GPU-derived ML-DSA public seeds against the CPU. They take about half a minute on an RTX 5090 and about 25 seconds on an M5 Max.

The tests for `ssh-mldsa44-ed25519` keys use key files written by OpenSSH itself (`testdata/openssh`): from the seeds in those files both implementations must derive the same public keys and fingerprints and write the same private key files, byte for byte, with and without a passphrase.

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
A unit test fails if the PTX was not regenerated after a change to the kernel. The curve, SHA-512 and Keccak constants in the kernel come from `src-rust/gpu/consts.py`, which checks them against Python's `hashlib` and the RFC 8032 base point.

The Metal kernel for macOS is `src-rust/gpu/vanity.metal`. macOS compiles it when the tool starts, so there is nothing to regenerate. It follows `vanity.cu` step by step, with two exceptions: the larger table for Ed25519 keys, and Keccak lanes stored as two 32-bit halves (bit-interleaved), because Apple GPUs have 32-bit integer units. It uses the same constants, parameter layouts and result layouts, and a unit test checks that the two kernels agree. A change to one kernel usually needs the same change in the other. To compare launch sizes on a Mac, run `cargo test --release tuning -- --ignored --nocapture --test-threads=1` in `src-rust`. The last option runs one tuning test at a time; together they share the GPU and measure each other.

## Usage

```bash
# Basic usage (case-sensitive)
./dist/ssh-keygen-rust hello
./dist/ssh-keygen-go hello

# Case-insensitive search
./dist/ssh-keygen-rust --ci hello

# Encrypt the private key with a passphrase, write to a chosen path
./dist/ssh-keygen-go -p -o ~/.ssh/id_vanity hello

# Post-quantum key (needs OpenSSH 10.6 or newer to use)
./dist/ssh-keygen-rust -t mldsa44-ed25519 hello
./dist/ssh-keygen-go -t mldsa44-ed25519 --ci hello
```
```powershell
# Windows (PowerShell)
.\dist\ssh-keygen-rust.exe hello
.\dist\ssh-keygen-rust.exe --ci --device gpu hello
.\dist\ssh-keygen-go.exe -p -o $HOME\.ssh\id_vanity hello
.\dist\ssh-keygen-rust.exe -t mldsa44-ed25519 hello
```

| Option | Meaning |
|---|---|
| `-t`, `--type TYPE` | Key type: `ed25519` (default) or `mldsa44-ed25519`; see [Key Types](#key-types) |
| `--ci` | Case-insensitive search |
| `-o`, `--output PATH` | Private key file (default `id_ed25519` or `id_mldsa44_ed25519`); the public key goes to `PATH.pub` |
| `-f`, `--force` | Overwrite existing key files |
| `-p`, `--passphrase` | Prompt for a passphrase (no echo) and encrypt the private key |
| `-j`, `--threads N` | Number of worker threads for the CPU search (default: all CPU threads) |
| `-d`, `--device DEVICE` | Rust only: `auto` (default) uses the GPUs (NVIDIA on Linux and Windows, Apple on macOS) if any pass the self-test, else the CPU; `gpu` fails instead of falling back; `cpu` never uses the GPU |
| `--gpus LIST` | Rust only: which GPUs to use, numbered as `nvidia-smi` shows them, e.g. `0` or `0,2` (default: all). On macOS, the numbers follow the order in which Metal lists the GPUs; a Mac with Apple silicon has one GPU, `0`. With the default, a GPU that fails its self-test is skipped with a warning; a GPU named here must work |

The target may only contain base64 characters (`A-Z a-z 0-9 + /`). For an Ed25519 key it is matched against the 43 characters of the public key that actually depend on the key; the fixed `AAAAC3NzaC1lZDI1NTE5AAAAI` header never counts as a match. For an `ssh-mldsa44-ed25519` key it is matched against the 42 characters that follow the fixed header.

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

A post-quantum key is too long to print, so only its start is shown; the whole key is in the `.pub` file:

```
Searching for mldsa44-ed25519 key containing: Yegor7 (case-sensitive)
Using GPU 0 (NVIDIA GeForce RTX 5090); expect about 1.9 billion attempts on average

Match found after 2673868800 attempts!
Keys written to id_mldsa44_ed25519 and id_mldsa44_ed25519.pub
Public key: ssh-mldsa44-ed25519 AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA+Ia51q3YRGMAa7ld7wEQMy3jCB/Yegor7aGHzXBapS... (1750 more characters; the whole key is in id_mldsa44_ed25519.pub)
Fingerprint: SHA256:LqUzNzUInxPb2KRiTrROwEb27F72Xxa34AEthgQgJJI
Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f id_mldsa44_ed25519
Note: this key type needs OpenSSH 10.6 or newer on both the client and the server.
```

Longer searches show a live progress line:

```
Attempts: 60674539520 | Rate: 260.2M/s | Avg: 259.8M/s | Elapsed: 3m53s | ETA: ~7m38s avg (40% chance by now)
```

Every key is an independent try, so the expected time *remaining* never shrinks and a countdown would mislead. The ETA is instead the average total time at the current speed, and the percentage is the chance that a match would have turned up by now. When output is not a terminal (a log file or CI job), progress is printed as one line every 10 seconds instead of a redrawn line.

## Security

- **Randomness:** every candidate key gets its own 256-bit seed from the operating system's CSPRNG. Selecting keys by their public text does not weaken them.
- **Post-quantum keys:** the search picks the ML-DSA seed by a hash of it that is part of the public key anyway. The key that is saved is then generated from that seed by a standard library (`ml-dsa` in Rust, `filippo.io/mldsa` in Go) and is rejected unless it has the same first 32 bytes and really contains the target. The Ed25519 half gets a separate fresh seed from the operating system's CSPRNG; the two halves never share key material.
- **Compatibility of post-quantum keys:** the file formats are checked against key files written by OpenSSH (see [Tests](#tests)). The keys have not yet been tried against a running OpenSSH 10.6.
- **No silent overwrite:** the tool refuses to start if the output files exist, unless `-f` is given.
- **File permissions:** the private key is created readable by the current user only, atomically at creation. On Linux and macOS that is mode 600; on Windows it is an access list limited to the current user, SYSTEM and Administrators, with inheritance from the folder turned off.
- **Passphrase:** with `-p` the private key is encrypted the way `ssh-keygen` does it (bcrypt KDF, AES-256-CTR). Without it the key is stored unencrypted and the tool says so. When stdin is not a terminal, the passphrase is read as one line from stdin; a leading byte-order mark, which Windows PowerShell 5.1 adds to piped text, is ignored. Windows PowerShell 5.1 can also replace non-ASCII characters in piped text with `?`, so on Windows prefer the interactive prompt or an ASCII passphrase.
- **GPU randomness:** on the GPU, seeds are ChaCha20 keystream under a fresh 256-bit key drawn from the operating system's CSPRNG for every kernel launch (the same construction operating systems use for their own random generators), so no seed is ever produced twice.
- **GPU results are re-checked on the CPU:** the GPU only reports which ChaCha20 block matched. The tool recomputes that seed with the audited `chacha20` crate, derives the key with `ed25519-dalek` (or `ml-dsa` for a post-quantum key) and re-tests the pattern; a key that fails any of these is never saved. Before searching, a self-test compares the GPU with the CPU, and the GPU is not used if anything differs. For Ed25519 keys it checks the RFC 8032 test key, random seeds, ChaCha20 output and a full batch of the search kernel; for post-quantum keys, a full batch of their search kernel, which also checks the ChaCha20 output.
- **GPU side channels:** in an Ed25519 search the GPU's table lookups depend on secret key bytes, so unlike the CPU path they are not constant-time. That only matters if an attacker can run code on the same GPU while you search; use `--device cpu` if that is a concern. On a Mac, the GPU shares its memory and last-level cache with the CPU, so this also applies to programs that run on the CPU at the same time. The search for post-quantum keys has no such lookups. The ChaCha20 key is wiped from GPU memory after the search, but per-thread scratch memory on the GPU is not.
- **A vanity pattern is not authentication.** Anyone can generate another key with the same pattern at the same cost, so always verify the full fingerprint.

## Notes

- Each extra character makes the search about 64 times longer (about 32 times for a letter with `--ci`). The tool prints the expected number of attempts before it starts.
- Generated keys are standard OpenSSH keys of the chosen type. The private key file of a post-quantum key holds only the two 32-byte seeds and the public key, as OpenSSH writes it.
- Passphrase protection works the same way for both key types.
- If the destination becomes unwritable during a long search, the key is saved beside it as `<output>.recovered-<timestamp>` instead of being lost.
