# SSH Key Generator

A high-performance SSH key generator that searches for keys containing a specific sequence in their public key. It makes the post-quantum hybrid keys of OpenSSH: `ssh-mldsa87-p384` (OpenSSH 10.7) and `ssh-mldsa44-ed25519` (OpenSSH 10.6). Available in both **Rust** and **Go** implementations with the same command-line interface. The Rust version can also search on an NVIDIA GPU, or on the GPU of a Mac with Apple silicon.

## What It Does

The tool generates key pairs until it finds one whose public key text contains your target sequence, then writes the pair in OpenSSH format. Both implementations use every CPU thread. The Rust version uses the GPU instead when one is available: NVIDIA GPUs through CUDA on Linux and Windows, and Apple GPUs through Metal on macOS.

## Key Types

| `-t` | Key | Works with | Public key length |
|---|---|---|---|
| `mldsa87-p384` (default) | ML-DSA-87 and ECDSA P-384 used together (`ssh-mldsa87-p384`) | OpenSSH 10.7 or newer, on both client and server | 3624 characters |
| `mldsa44-ed25519` | ML-DSA-44 and Ed25519 used together (`ssh-mldsa44-ed25519`) | OpenSSH 10.6 or newer, on both client and server | 1828 characters |

Both are hybrids: a signature is only accepted if both its ML-DSA half (FIPS 204, post-quantum) and its elliptic-curve half verify, so a key stays safe as long as either algorithm does. In particular, the Ed25519 half of an `ssh-mldsa44-ed25519` key cannot make it weaker than ML-DSA-44 alone.

`mldsa87-p384` is the default because both of its halves are the ones current US government guidance names: ML-DSA-87 is the signature algorithm of CNSA 2.0, and P-384 is one of the two elliptic curves (with P-521) that the guidance still accepts during the transition. That guidance does not say anything about hybrid keys as such. `mldsa44-ed25519` is for hosts that still run OpenSSH 10.6; it is post-quantum too, but with the smaller ML-DSA parameter set.

### Ed25519-only keys are no longer generated

Earlier versions made plain `ssh-ed25519` keys by default. That key type was removed in version 0.3.0. An Ed25519 key is not safe against a large quantum computer, and the [US government joint statement of December 2026](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4687735/usg-follow-up-joint-statement-on-post-quantum-cryptography/) names Ed25519 among the 256-bit curves to move away from first; see also [What to Make of the NSA Advisory](https://words.filippo.io/nsa-advisory/) for background. `-t ed25519` now fails with a message that names the two key types above. Keys made by earlier versions keep working in OpenSSH; replace them when your hosts run OpenSSH 10.6 or newer.

### What is searched

The public key starts with a fixed header: 32 characters for `mldsa87-p384` (`AAAAEHNzaC1tbGRzYTg3LXAzODQAAAqF`), 36 for `mldsa44-ed25519` (`AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA`). The tool searches the 42 characters that follow it. Those characters encode the first 32 bytes of the ML-DSA public key, which are a plain hash of the private seed, so a candidate costs one hash instead of a key generation. The rest of the public key is not searched.

## Performance

Both key types search at the same speed: a candidate costs one Keccak permutation for either. The rates below were measured for `mldsa44-ed25519` on a Ryzen 9 9950X3D (16 cores, 32 threads) with an RTX 5090 on Windows 11 (portable builds), and on a MacBook Pro with an M5 Max (18 CPU cores, 40 GPU cores) on macOS 27. On the Ryzen machine, `mldsa87-p384` was then measured next to `mldsa44-ed25519` while other programs were using the CPU and the GPU: over 30 seconds both averaged about 4.5 billion keys per second on the GPU, and both CPU implementations gave 52 to 58 million for either key type, with no consistent difference. `mldsa87-p384` has not been measured on an idle machine or on a Mac.

| Implementation | Keys per second |
|---|---|
| 🦀 Rust on the GPU (RTX 5090, 600 W) | ~5,500,000,000 |
| 🦀 Rust on the GPU (M5 Max, 40 cores) | ~450,000,000 |
| 🦀 Rust on the CPU | ~69,000,000 |
| 🐹 Go | ~67,000,000 |
| 🦀 Rust on the CPU (M5 Max, 18 threads) | ~10,000,000 |

The M5 Max GPU rate is the average over one minute: it starts near 540 million and settles near 430 million as the laptop gets hot. With several NVIDIA GPUs, each card searches independently, so speed scales with the number of cards; a workstation with several cards has not been measured since version 0.3.0.

Average time to find a case-sensitive target:

| Target length | RTX 5090 | M5 Max | CPU (Rust, 32 threads) |
|---|---|---|---|
| 6 characters | under a second | ~4 seconds | ~27 seconds |
| 7 characters | ~22 seconds | ~4.5 minutes | ~30 minutes |
| 8 characters | ~24 minutes | ~5 hours | ~32 hours |
| 9 characters | ~27 hours | ~14 days | ~89 days |
| 10 characters | ~73 days | ~2.5 years | ~16 years |

These are averages: the search is random, so any single run can take several times longer or much less.

The search is this fast because a candidate costs one Keccak permutation, the hash that gives the first 32 bytes of the ML-DSA public key. The full ML-DSA key and the elliptic-curve key are generated only once, for the seed that matched.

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
- About 2 GB of free memory on each GPU used (per-thread scratch space that CUDA reserves for every thread the card can run at once). A card that is busy with something else, such as a loaded model, fails with `out of memory`
- Nothing else: the CUDA toolkit is **not** needed to build or run. The GPU code ships as PTX inside the binary and the driver compiles it for your card on first use.

### GPU search on macOS (optional)
- A Mac with Apple silicon. The Metal code was tested on an M5 Max with macOS 27 in version 0.2.0. Version 0.3.0 changed it (see [Changing the GPU kernel](#changing-the-gpu-kernel)), and that change has not yet been run on a Mac.
- About 0.2 GB of free memory while the search runs.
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
GPU tests are skipped when no GPU is present; setting `REQUIRE_GPU=1` makes a missing GPU a failure instead. The soak test checks about 67 million GPU-derived ML-DSA public seeds, half for each key type, against the CPU. It takes about five seconds on an RTX 5090.

The tests use key files written by OpenSSH itself (`testdata/openssh`), for both key types: from the secrets in those files both implementations must derive the same public keys and fingerprints and write the same private key files, byte for byte, with and without a passphrase.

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
A unit test fails if the PTX was not regenerated after a change to the kernel. The Keccak constants in the kernel come from `src-rust/gpu/consts.py`, which also checks the kernel's way of computing the public seed against Python's `hashlib` for both key types.

The Metal kernel for macOS is `src-rust/gpu/vanity.metal`. macOS compiles it when the tool starts, so there is nothing to regenerate. It follows `vanity.cu` step by step, with one exception: Keccak lanes are stored as two 32-bit halves (bit-interleaved), because Apple GPUs have 32-bit integer units. It uses the same constants, parameter layout and result layout, and a unit test checks that the two kernels agree. A change to one kernel usually needs the same change in the other. To compare launch sizes, run `cargo test --release tuning -- --ignored --nocapture --test-threads=1` in `src-rust`.

Version 0.3.0 removed the Ed25519 code from both kernels and made the key type a parameter of the search kernel. The CUDA kernel was tested on an RTX 5090. The Metal kernel could not be run for that change: its code was compiled as C++ and run on a CPU, where the public seeds and match decisions agreed with Python's `hashlib` for both key types, and the Rust code around it was type-checked for macOS. Run `cargo test --release` on a Mac before relying on it there; the tool also self-tests the GPU every time it starts and falls back to the CPU if the GPU disagrees with it.

## Usage

```bash
# Basic usage (case-sensitive)
./dist/ssh-keygen-rust hello
./dist/ssh-keygen-go hello

# Case-insensitive search
./dist/ssh-keygen-rust --ci hello

# Encrypt the private key with a passphrase, write to a chosen path
./dist/ssh-keygen-go -p -o ~/.ssh/id_vanity hello

# Key for hosts that still run OpenSSH 10.6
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
| `-t`, `--type TYPE` | Key type: `mldsa87-p384` (default) or `mldsa44-ed25519`; see [Key Types](#key-types) |
| `--ci` | Case-insensitive search |
| `-o`, `--output PATH` | Private key file (default `id_mldsa87_p384` or `id_mldsa44_ed25519`, the names OpenSSH uses); the public key goes to `PATH.pub` |
| `-f`, `--force` | Overwrite existing key files |
| `-p`, `--passphrase` | Prompt for a passphrase (no echo) and encrypt the private key |
| `-j`, `--threads N` | Number of worker threads for the CPU search (default: all CPU threads) |
| `-d`, `--device DEVICE` | Rust only: `auto` (default) uses the GPUs (NVIDIA on Linux and Windows, Apple on macOS) if any pass the self-test, else the CPU; `gpu` fails instead of falling back; `cpu` never uses the GPU |
| `--gpus LIST` | Rust only: which GPUs to use, numbered as `nvidia-smi` shows them, e.g. `0` or `0,2` (default: all). On macOS, the numbers follow the order in which Metal lists the GPUs; a Mac with Apple silicon has one GPU, `0`. With the default, a GPU that fails its self-test is skipped with a warning; a GPU named here must work |

The target may only contain base64 characters (`A-Z a-z 0-9 + /`) and can be up to 42 characters long. It is matched against the 42 characters that follow the fixed header of the public key; the header itself never counts as a match.

## Output

```
Searching for mldsa87-p384 key containing: Yegor7 (case-sensitive)
Using GPU 0 (NVIDIA GeForce RTX 5090); expect about 1.9 billion attempts on average

Match found after 3208642560 attempts!
Keys written to id_mldsa87_p384 and id_mldsa87_p384.pub
Public key: ssh-mldsa87-p384 AAAAEHNzaC1tbGRzYTg3LXAzODQAAAqFUr6aH1ioKZiFrLyLa3yu4KAYegor7A+NKSMHV6jyFg... (3550 more characters; the whole key is in id_mldsa87_p384.pub)
Fingerprint: SHA256:VXXF8nJHwa4yWtavpdisjir5jA2Sblnmx/0EnZPzq44
Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f id_mldsa87_p384
Note: this key type needs OpenSSH 10.7 or newer on both the client and the server.
```

The public key is too long to print, so only its start is shown, up to the end of the searched part; the whole key is in the `.pub` file.

Longer searches show a live progress line (this one is from an RTX 5090 that another program was using at the same time):

```
Attempts: 50090475520 | Rate: 1745.5M/s | Avg: 1668.5M/s | Elapsed: 30s | ETA: ~1h20m20s avg (1% chance by now)
```

Every key is an independent try, so the expected time *remaining* never shrinks and a countdown would mislead. The ETA is instead the average total time at the current speed, and the percentage is the chance that a match would have turned up by now. When output is not a terminal (a log file or CI job), progress is printed as one line every 10 seconds instead of a redrawn line.

## Security

- **Randomness:** every candidate key gets its own 256-bit seed from the operating system's CSPRNG. Selecting keys by their public text does not weaken them.
- **How a key is made:** the search picks the ML-DSA seed by a hash of it that is part of the public key anyway. The key that is saved is then generated from that seed by a standard library (`ml-dsa` in Rust, `filippo.io/mldsa` in Go) and is rejected unless it has the same first 32 bytes and really contains the target. The elliptic-curve half gets a separate fresh secret from the operating system's CSPRNG (an Ed25519 seed, or a P-384 private key from the `p384` crate in Rust and `crypto/ecdh` in Go); the two halves never share key material.
- **Compatibility:** the file formats are checked against key files written by OpenSSH 10.7 (see [Tests](#tests)). Version 0.3.0 was also tried against OpenSSH 10.7 built from source on Linux: keys of both types from the Rust CPU search, the Rust GPU search and the Go version, with and without a passphrase, were read by its `ssh-keygen`, signed and verified with `ssh-keygen -Y`, and used to log in to its `sshd`, which also ran with a generated `ssh-mldsa87-p384` key as its host key. A further 9500 `ssh-mldsa87-p384` keys were read back by its `ssh-keygen` with the same public key every time. OpenSSH 10.6 itself has not been tried.
- **No silent overwrite:** the tool refuses to start if the output files exist, unless `-f` is given.
- **File permissions:** the private key is created readable by the current user only, atomically at creation. On Linux and macOS that is mode 600; on Windows it is an access list limited to the current user, SYSTEM and Administrators, with inheritance from the folder turned off.
- **Passphrase:** with `-p` the private key is encrypted the way `ssh-keygen` does it (bcrypt KDF, AES-256-CTR). Without it the key is stored unencrypted and the tool says so. When stdin is not a terminal, the passphrase is read as one line from stdin; a leading byte-order mark, which Windows PowerShell 5.1 adds to piped text, is ignored. Windows PowerShell 5.1 can also replace non-ASCII characters in piped text with `?`, so on Windows prefer the interactive prompt or an ASCII passphrase.
- **GPU randomness:** on the GPU, seeds are ChaCha20 keystream under a fresh 256-bit key drawn from the operating system's CSPRNG for every kernel launch (the same construction operating systems use for their own random generators), so no seed is ever produced twice.
- **GPU results are re-checked on the CPU:** the GPU only reports which ChaCha20 block matched. The tool recomputes that seed with the audited `chacha20` crate, generates the key with `ml-dsa` and re-tests the pattern; a key that fails any of these is never saved. Before searching, a self-test compares the GPU with the CPU for the chosen key type, and the GPU is not used if anything differs: it checks the ChaCha20 output and every public seed and match decision of a launch of the search kernel.
- **GPU memory:** the ChaCha20 key is wiped from GPU memory after the search, but per-thread scratch memory on the GPU is not. The search has no table lookups that depend on secret bytes. If other people can run code on the same GPU while you search, use `--device cpu`.
- **A vanity pattern is not authentication.** Anyone can generate another key with the same pattern at the same cost, so always verify the full fingerprint.

## Notes

- Each extra character makes the search about 64 times longer (about 32 times for a letter with `--ci`). The tool prints the expected number of attempts before it starts.
- Generated keys are standard OpenSSH keys of the chosen type. The private key file holds the 32-byte ML-DSA seed, the secret of the elliptic-curve half (a 32-byte Ed25519 seed or the P-384 private number) and the public key, as OpenSSH writes it.
- Passphrase protection works the same way for both key types.
- To use a key, the SSH client and the server must both be new enough for its type (see [Key Types](#key-types)). `ssh -Q key` lists the key types an installed OpenSSH supports.
- If the destination becomes unwritable during a long search, the key is saved beside it as `<output>.recovered-<timestamp>` instead of being lost.
