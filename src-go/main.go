package main

import (
	"bufio"
	"bytes"
	"crypto/ed25519"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/crypto/ssh"
	"golang.org/x/term"
)

type options struct {
	keyType         keyType
	target          string
	caseInsensitive bool
	output          string
	force           bool
	passphrase      bool
	workers         int
}

func parseArgs(args []string) (*options, error) {
	o := &options{}
	fs := flag.NewFlagSet("ssh-keygen", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Usage: %s [options] <target_sequence>\n\nOptions:\n", os.Args[0])
		fmt.Fprintln(fs.Output(), "  -t, --type TYPE    key type: ed25519 (default) or mldsa44-ed25519, the post-quantum hybrid of OpenSSH 10.6")
		fmt.Fprintln(fs.Output(), "  --ci               case-insensitive search")
		fmt.Fprintln(fs.Output(), "  -o, --output PATH  private key file (default id_ed25519 or id_mldsa44_ed25519); public key goes to PATH.pub")
		fmt.Fprintln(fs.Output(), "  -f, --force        overwrite existing key files")
		fmt.Fprintln(fs.Output(), "  -p, --passphrase   prompt for a passphrase and encrypt the private key")
		fmt.Fprintln(fs.Output(), "  -j, --threads N    number of worker threads (default: all CPU threads)")
	}
	typeName, outputSet := "ed25519", false
	fs.StringVar(&typeName, "t", typeName, "")
	fs.StringVar(&typeName, "type", typeName, "")
	fs.BoolVar(&o.caseInsensitive, "ci", false, "")
	setOutput := func(path string) error {
		o.output, outputSet = path, true
		return nil
	}
	fs.Func("o", "", setOutput)
	fs.Func("output", "", setOutput)
	fs.BoolVar(&o.force, "f", false, "")
	fs.BoolVar(&o.force, "force", false, "")
	fs.BoolVar(&o.passphrase, "p", false, "")
	fs.BoolVar(&o.passphrase, "passphrase", false, "")
	fs.IntVar(&o.workers, "j", runtime.NumCPU(), "")
	fs.IntVar(&o.workers, "threads", runtime.NumCPU(), "")
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return nil, errors.New("expected exactly one target sequence")
	}
	o.target = fs.Arg(0)
	var err error
	if o.keyType, err = parseKeyType(typeName); err != nil {
		return nil, err
	}
	if !outputSet {
		o.output = o.keyType.defaultOutput()
	}
	if o.output == "" {
		return nil, errors.New("output path cannot be empty")
	}
	if o.workers < 1 {
		return nil, errors.New("threads must be at least 1")
	}
	return o, nil
}

// readPassphrase asks for a passphrase without echoing it. When stdin is not
// a terminal (for example when piped from a script) one line is read from it.
func readPassphrase() ([]byte, error) {
	fd := int(os.Stdin.Fd())
	var pass []byte
	if term.IsTerminal(fd) {
		fmt.Fprint(os.Stderr, "Enter passphrase: ")
		first, err := term.ReadPassword(fd)
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return nil, err
		}
		fmt.Fprint(os.Stderr, "Enter same passphrase again: ")
		second, err := term.ReadPassword(fd)
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return nil, err
		}
		if !bytes.Equal(first, second) {
			return nil, errors.New("passphrases do not match")
		}
		pass = first
	} else {
		line, err := bufio.NewReader(os.Stdin).ReadString('\n')
		if err != nil && line == "" {
			return nil, fmt.Errorf("reading passphrase from stdin: %w", err)
		}
		pass = []byte(cleanPipedPassphrase(line))
	}
	if len(pass) == 0 {
		return nil, errors.New("passphrase cannot be empty")
	}
	return pass, nil
}

// cleanPipedPassphrase removes the line ending and a leading byte-order mark.
// Windows PowerShell 5.1 starts piped text with a UTF-8 BOM; keeping it would
// encrypt the key with a passphrase nobody can type.
func cleanPipedPassphrase(line string) string {
	return strings.TrimPrefix(strings.TrimRight(line, "\r\n"), "\ufeff")
}

func formatCount(n float64) string {
	switch {
	case n >= 1e12:
		return fmt.Sprintf("%.1f trillion", n/1e12)
	case n >= 1e9:
		return fmt.Sprintf("%.1f billion", n/1e9)
	case n >= 1e6:
		return fmt.Sprintf("%.1f million", n/1e6)
	default:
		return fmt.Sprintf("%.0f", n)
	}
}

// progress prints the attempt rate until done is closed. On a terminal it
// redraws one line every second; otherwise it prints a line every 10 seconds
// so that logs stay readable.
// formatDuration gives "45s", "3m53s", "2h05m10s", "5.4 days" or "1.2 years".
func formatDuration(seconds float64) string {
	const day, year = 86400.0, 365.25 * 86400.0
	switch {
	case math.IsInf(seconds, 0) || math.IsNaN(seconds):
		return "forever"
	case seconds < 60:
		return fmt.Sprintf("%ds", int64(math.Round(math.Max(seconds, 0))))
	case seconds < 3600:
		s := int64(math.Round(seconds))
		return fmt.Sprintf("%dm%02ds", s/60, s%60)
	case seconds < day:
		s := int64(math.Round(seconds))
		return fmt.Sprintf("%dh%02dm%02ds", s/3600, s%3600/60, s%60)
	case seconds < year:
		return fmt.Sprintf("%.1f days", seconds/day)
	case seconds < 1e6*year:
		return fmt.Sprintf("%.1f years", seconds/year)
	default:
		return fmt.Sprintf("%.1e years", seconds/year)
	}
}

// progressLine formats one progress update. The search is memoryless, so
// instead of a countdown it gives the average total time at the current speed
// and the chance that a match would have turned up by now.
func progressLine(attempts uint64, rate, avg float64, elapsed time.Duration, expected float64) string {
	chance := 100 * (1 - math.Exp(-float64(attempts)/expected))
	return fmt.Sprintf("Attempts: %d | Rate: %.1fM/s | Avg: %.1fM/s | Elapsed: %s | ETA: ~%s avg (%.0f%% chance by now)",
		attempts, rate/1e6, avg/1e6, formatDuration(math.Floor(elapsed.Seconds())),
		formatDuration(expected/avg), chance)
}

func progress(total *atomic.Uint64, done <-chan struct{}, wg *sync.WaitGroup, expected float64) {
	defer wg.Done()
	tty := term.IsTerminal(int(os.Stdout.Fd()))
	interval := time.Second
	if !tty {
		interval = 10 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	start := time.Now()
	last, lastTime := uint64(0), start
	printed := false
	for {
		select {
		case <-done:
			if tty && printed {
				fmt.Println()
			}
			return
		case now := <-ticker.C:
			current := total.Load()
			rate := float64(current-last) / now.Sub(lastTime).Seconds()
			avg := float64(current) / now.Sub(start).Seconds()
			line := progressLine(current, rate, avg, now.Sub(start), expected)
			if tty {
				// Clear to the end of the line in case the previous one was longer.
				fmt.Printf("\r%s\x1b[K", line)
			} else {
				fmt.Println(line)
			}
			printed = true
			last, lastTime = current, now
		}
	}
}

func marshalKeyPair(priv ed25519.PrivateKey, passphrase []byte) (privPEM, pubLine []byte, fingerprint string, err error) {
	var block *pem.Block
	if passphrase != nil {
		block, err = ssh.MarshalPrivateKeyWithPassphrase(priv, "", passphrase)
	} else {
		block, err = ssh.MarshalPrivateKey(priv, "")
	}
	if err != nil {
		return nil, nil, "", fmt.Errorf("marshaling private key: %w", err)
	}
	sshPub, err := ssh.NewPublicKey(priv.Public())
	if err != nil {
		return nil, nil, "", fmt.Errorf("marshaling public key: %w", err)
	}
	// MarshalAuthorizedKey ends the line with a newline.
	return pem.EncodeToMemory(block), ssh.MarshalAuthorizedKey(sshPub), ssh.FingerprintSHA256(sshPub), nil
}

// publicKeySummary is the public key as shown on screen. An
// ssh-mldsa44-ed25519 key is 1828 characters long, so only its start, where
// the target is, is printed.
func publicKeySummary(kt keyType, pubLine []byte, pubPath string) string {
	line := strings.TrimSpace(string(pubLine))
	if kt != keyMldsa44Ed25519 {
		return line
	}
	shown := len(mldsaKeyTypeName) + 1 + 36 + mldsaSearchableLen
	return fmt.Sprintf("%s... (%d more characters; the whole key is in %s)", line[:shown], len(line)-shown, pubPath)
}

func run() error {
	opts, err := parseArgs(os.Args[1:])
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	m, err := newMatcherFor(opts.keyType, opts.target, opts.caseInsensitive)
	if err != nil {
		return err
	}

	privPath, pubPath := opts.output, opts.output+".pub"
	if !opts.force {
		if err := checkNotExists(privPath, pubPath); err != nil {
			return err
		}
	}

	// Ask up front: the search may finish hours later with nobody watching.
	var passphrase []byte
	if opts.passphrase {
		if passphrase, err = readPassphrase(); err != nil {
			return err
		}
	}

	searchType := "case-sensitive"
	if opts.caseInsensitive {
		searchType = "case-insensitive"
	}
	fmt.Printf("Searching for %s key containing: %s (%s)\n", opts.keyType, opts.target, searchType)
	fmt.Printf("Using %d worker threads; expect about %s attempts on average\n",
		opts.workers, formatCount(m.expectedAttempts()))

	var (
		total   atomic.Uint64
		stop    atomic.Bool
		workers sync.WaitGroup
		display sync.WaitGroup
	)
	results := make(chan result, opts.workers)
	done := make(chan struct{})
	interrupt := make(chan os.Signal, 1)
	signal.Notify(interrupt, os.Interrupt)

	display.Add(1)
	go progress(&total, done, &display, m.expectedAttempts())
	for i := 0; i < opts.workers; i++ {
		workers.Add(1)
		go func() {
			defer workers.Done()
			if opts.keyType == keyMldsa44Ed25519 {
				searchMldsa(m, &total, &stop, results)
			} else {
				search(m, &total, &stop, results)
			}
		}()
	}

	var res result
	interrupted := false
	select {
	case res = <-results:
	case <-interrupt:
		interrupted = true
	}
	stop.Store(true)
	workers.Wait()
	close(done)
	display.Wait()

	if interrupted {
		return fmt.Errorf("search interrupted after %d attempts", total.Load())
	}
	if res.err != nil {
		return res.err
	}

	var privPEM, pubLine []byte
	var fingerprint string
	if res.composite != nil {
		privPEM, pubLine, fingerprint, err = res.composite.marshal(passphrase)
	} else {
		privPEM, pubLine, fingerprint, err = marshalKeyPair(res.priv, passphrase)
	}
	if err != nil {
		return err
	}
	fmt.Printf("\nMatch found after %d attempts!\n", total.Load())

	if err := saveKeyPair(privPath, pubPath, privPEM, pubLine, opts.force); err != nil {
		// Do not throw away the result of a long search because the
		// destination became unusable while it ran.
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		privPath = fmt.Sprintf("%s.recovered-%d", opts.output, time.Now().Unix())
		pubPath = privPath + ".pub"
		if err2 := saveKeyPair(privPath, pubPath, privPEM, pubLine, false); err2 != nil {
			return fmt.Errorf("could not save the key anywhere: %w", err2)
		}
		fmt.Fprintf(os.Stderr, "The key was saved under a different name instead.\n")
	}

	fmt.Printf("Keys written to %s and %s\n", privPath, pubPath)
	fmt.Printf("Public key: %s\n", publicKeySummary(opts.keyType, pubLine, pubPath))
	fmt.Printf("Fingerprint: %s\n", fingerprint)
	if passphrase == nil {
		fmt.Printf("Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f %s\n", privPath)
	}
	if opts.keyType == keyMldsa44Ed25519 {
		fmt.Println("Note: this key type needs OpenSSH 10.6 or newer on both the client and the server.")
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}
