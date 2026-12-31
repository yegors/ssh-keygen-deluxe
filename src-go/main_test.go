package main

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func TestSaveKeyPairRefusesOverwrite(t *testing.T) {
	dir := t.TempDir()
	priv, pub := filepath.Join(dir, "key"), filepath.Join(dir, "key.pub")

	if err := checkNotExists(priv, pub); err != nil {
		t.Fatal(err)
	}
	if err := saveKeyPair(priv, pub, []byte("PRIVATE-1"), []byte("PUBLIC-1\n"), false); err != nil {
		t.Fatal(err)
	}
	if err := checkNotExists(priv, pub); err == nil {
		t.Error("checkNotExists did not notice the existing key")
	}
	if err := saveKeyPair(priv, pub, []byte("PRIVATE-2"), []byte("PUBLIC-2\n"), false); err == nil {
		t.Fatal("existing key was overwritten without -f")
	}
	if got, _ := os.ReadFile(priv); string(got) != "PRIVATE-1" {
		t.Fatalf("private key changed to %q", got)
	}

	if err := saveKeyPair(priv, pub, []byte("PRIVATE-3"), []byte("PUBLIC-3\n"), true); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(priv); string(got) != "PRIVATE-3" {
		t.Fatalf("forced write left %q", got)
	}
	if got, _ := os.ReadFile(pub); string(got) != "PUBLIC-3\n" {
		t.Fatalf("forced write left public %q", got)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 2 {
		t.Errorf("temporary files left behind: %v", entries)
	}
}

func TestPrivateKeyFileMode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("mode bits do not apply on Windows; see TestPrivateKeyACL")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "key")

	// A pre-existing world-readable file must not pass its mode on.
	if err := os.WriteFile(path, []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeKeyFile(path, []byte("new"), true, true); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("private key mode is %o, want 600", info.Mode().Perm())
	}
}

func TestCleanPipedPassphrase(t *testing.T) {
	for in, want := range map[string]string{
		"secret\n":            "secret",
		"secret\r\n":          "secret",
		"secret":              "secret",
		"\ufeffsecret\r\n":    "secret", // Windows PowerShell 5.1 pipe
		"  spaced  \n":        "  spaced  ",
		"inner\ufeffmark\r\n": "inner\ufeffmark",
	} {
		if got := cleanPipedPassphrase(in); got != want {
			t.Errorf("cleanPipedPassphrase(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestFormatDuration(t *testing.T) {
	for _, c := range []struct {
		seconds float64
		want    string
	}{
		{0, "0s"}, {45, "45s"}, {233, "3m53s"}, {7510, "2h05m10s"},
		{466560, "5.4 days"}, {37869120, "1.2 years"}, {math.Inf(1), "forever"},
	} {
		if got := formatDuration(c.seconds); got != c.want {
			t.Errorf("formatDuration(%v) = %q, want %q", c.seconds, got, c.want)
		}
	}
}

func TestProgressLine(t *testing.T) {
	got := progressLine(60674539520, 260218423, 259811816, 233*time.Second, 1.189e11)
	want := "Attempts: 60674539520 | Rate: 260.2M/s | Avg: 259.8M/s | Elapsed: 3m53s | ETA: ~7m38s avg (40% chance by now)"
	if got != want {
		t.Errorf("progressLine:\n got %s\nwant %s", got, want)
	}
}

func TestParseArgs(t *testing.T) {
	o, err := parseArgs([]string{"--ci", "-f", "-o", "mykey", "-j", "3", "hello"})
	if err != nil {
		t.Fatal(err)
	}
	if !o.caseInsensitive || !o.force || o.output != "mykey" || o.workers != 3 || o.target != "hello" {
		t.Fatalf("unexpected options %+v", o)
	}
	if _, err := parseArgs([]string{}); err == nil {
		t.Error("missing target accepted")
	}
	if _, err := parseArgs([]string{"-j", "0", "x"}); err == nil {
		t.Error("zero threads accepted")
	}
}
