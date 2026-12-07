package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"time"
	"unsafe"
)

func TestGaloisField(t *testing.T) {
	for a := 1; a < 256; a++ {
		if got := galMul(byte(a), galInv(byte(a))); got != 1 {
			t.Fatalf("%d * inv(%d) = %d, want 1", a, a, got)
		}
		if got := galMul(byte(a), 1); got != byte(a) {
			t.Fatalf("%d * 1 = %d", a, got)
		}
	}
	// Distributivity and commutativity, spot-checked over the whole field.
	for a := range 256 {
		for b := range 256 {
			ab := galMul(byte(a), byte(b))
			if ab != galMul(byte(b), byte(a)) {
				t.Fatalf("mul not commutative for %d,%d", a, b)
			}
			c := byte(a*7 + b*13)
			if galMul(byte(a), byte(b)^c) != ab^galMul(byte(a), c) {
				t.Fatalf("mul not distributive for %d,%d,%d", a, b, c)
			}
		}
	}
}

func TestMatrixInvert(t *testing.T) {
	enc := buildEncodingMatrix(5, 3)
	sub := matrix{enc[1], enc[5], enc[6], enc[3], enc[7]}
	inv, err := sub.invert()
	if err != nil {
		t.Fatal(err)
	}
	// sub * inv must be the identity.
	for r := range 5 {
		for c := range 5 {
			var v byte
			for k := range 5 {
				v ^= galMul(sub[r][k], inv[k][c])
			}
			want := byte(0)
			if r == c {
				want = 1
			}
			if v != want {
				t.Fatalf("(sub*inv)[%d][%d] = %d, want %d", r, c, v, want)
			}
		}
	}

	singular := matrix{{1, 2}, {1, 2}}
	if _, err := singular.invert(); !errors.Is(err, errSingular) {
		t.Fatalf("expected singular error, got %v", err)
	}
}

func TestNewValidation(t *testing.T) {
	for _, tc := range []struct{ k, m int }{{0, 1}, {-1, 2}, {3, -1}, {200, 57}} {
		if _, err := New(tc.k, tc.m); !errors.Is(err, ErrInvalidShardCount) {
			t.Errorf("New(%d,%d): got %v", tc.k, tc.m, err)
		}
	}
	for _, tc := range []struct{ k, m int }{{1, 0}, {1, 1}, {200, 56}, {255, 1}} {
		if _, err := New(tc.k, tc.m); err != nil {
			t.Errorf("New(%d,%d): %v", tc.k, tc.m, err)
		}
	}
}

// TestEveryErasurePattern removes every possible subset of up to m shards and
// checks that reconstruction restores the exact original shards.
func TestEveryErasurePattern(t *testing.T) {
	for _, tc := range []struct{ k, m int }{{1, 1}, {2, 2}, {4, 2}, {5, 3}, {6, 4}, {3, 0}} {
		enc, err := New(tc.k, tc.m)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(uint64(tc.k), uint64(tc.m)))
		data := make([]byte, 1000+rng.IntN(100))
		for i := range data {
			data[i] = byte(rng.Uint32())
		}
		orig, _ := enc.Split(data)
		if err := enc.Encode(orig); err != nil {
			t.Fatal(err)
		}
		if ok, err := enc.Verify(orig); !ok || err != nil {
			t.Fatalf("verify fresh encoding: %v %v", ok, err)
		}

		n := tc.k + tc.m
		for mask := 0; mask < 1<<n; mask++ {
			lost := bits.OnesCount(uint(mask))
			for _, dataOnly := range []bool{false, true} {
				shards := cloneShards(orig)
				for i := range n {
					if mask&(1<<i) != 0 {
						shards[i] = nil
					}
				}
				if dataOnly {
					err = enc.ReconstructData(shards)
				} else {
					err = enc.Reconstruct(shards)
				}
				if lost > tc.m {
					if !errors.Is(err, ErrTooFewShards) {
						t.Fatalf("k=%d m=%d mask=%b: want ErrTooFewShards, got %v", tc.k, tc.m, mask, err)
					}
					continue
				}
				if err != nil {
					t.Fatalf("k=%d m=%d mask=%b: %v", tc.k, tc.m, mask, err)
				}
				for i := range n {
					if dataOnly && i >= tc.k && shards[i] == nil {
						continue
					}
					if !bytes.Equal(shards[i], orig[i]) {
						t.Fatalf("k=%d m=%d mask=%b dataOnly=%v: shard %d differs", tc.k, tc.m, mask, dataOnly, i)
					}
				}
				var out bytes.Buffer
				if err := enc.Join(&out, shards, len(data)); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(out.Bytes(), data) {
					t.Fatalf("k=%d m=%d mask=%b: joined data differs", tc.k, tc.m, mask)
				}
			}
		}
	}
}

// TestHashRoundTripAllErasures generates a sizeable random payload, hashes it,
// splits and encodes it, then for every subset of shards deletes that subset,
// restores, joins, and checks the restored data's SHA-256 against the
// original's. Subsets larger than the parity count must fail cleanly with
// ErrTooFewShards.
func TestHashRoundTripAllErasures(t *testing.T) {
	size := 3<<20 + 12345 // ~3 MiB; not a multiple of the shard count, so padding is exercised
	if testing.Short() {
		size = 64<<10 + 123
	}
	rng := rand.New(rand.NewPCG(42, 1337))
	data := make([]byte, size)
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	wantHash := sha256.Sum256(data)

	for _, tc := range []struct{ k, m int }{{4, 2}, {6, 3}, {10, 4}} {
		t.Run(fmt.Sprintf("%d+%d", tc.k, tc.m), func(t *testing.T) {
			t.Parallel()
			enc, err := New(tc.k, tc.m)
			if err != nil {
				t.Fatal(err)
			}
			orig, err := enc.Split(data)
			if err != nil {
				t.Fatal(err)
			}
			if err := enc.Encode(orig); err != nil {
				t.Fatal(err)
			}

			n := tc.k + tc.m
			recovered, failed := 0, 0
			for mask := 0; mask < 1<<n; mask++ {
				// A shallow copy is enough: Reconstruct never writes to
				// present shards and allocates fresh slices for nil ones.
				shards := slices.Clone(orig)
				for i := range n {
					if mask&(1<<i) != 0 {
						shards[i] = nil
					}
				}

				err := enc.Reconstruct(shards)
				if bits.OnesCount(uint(mask)) > tc.m {
					if !errors.Is(err, ErrTooFewShards) {
						t.Fatalf("lost %b: want ErrTooFewShards, got %v", mask, err)
					}
					failed++
					continue
				}
				if err != nil {
					t.Fatalf("lost %b: %v", mask, err)
				}

				h := sha256.New()
				if err := enc.Join(h, shards, len(data)); err != nil {
					t.Fatalf("lost %b: join: %v", mask, err)
				}
				if got := h.Sum(nil); !bytes.Equal(got, wantHash[:]) {
					t.Fatalf("lost %b: hash %x, want %x", mask, got, wantHash)
				}
				recovered++
			}
			t.Logf("%d bytes, %d patterns recovered with matching SHA-256, %d correctly rejected",
				len(data), recovered, failed)
		})
	}
}

func TestLargeShardsCrossChunkBoundary(t *testing.T) {
	enc, _ := New(10, 4)
	data := make([]byte, 10*chunkSize+12345)
	for i := range data {
		data[i] = byte(i * 31)
	}
	shards, _ := enc.Split(data)
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	orig := cloneShards(shards)
	shards[0], shards[3], shards[9], shards[12] = nil, nil, nil, nil
	if err := enc.Reconstruct(shards); err != nil {
		t.Fatal(err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], orig[i]) {
			t.Fatalf("shard %d differs", i)
		}
	}
}

func TestVerifyDetectsCorruption(t *testing.T) {
	enc, _ := New(4, 2)
	shards, _ := enc.Split([]byte("the quick brown fox jumps over the lazy dog"))
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	shards[2][1] ^= 0x40
	if ok, err := enc.Verify(shards); ok || err != nil {
		t.Fatalf("Verify after corruption = %v, %v; want false, nil", ok, err)
	}
}

func TestEncodeAllocatesParity(t *testing.T) {
	enc, _ := New(3, 2)
	shards := [][]byte{{1, 2}, {3, 4}, {5, 6}, nil, nil}
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	if len(shards[3]) != 2 || len(shards[4]) != 2 {
		t.Fatal("parity shards not allocated")
	}
	if ok, _ := enc.Verify(shards); !ok {
		t.Fatal("verify failed")
	}
}

func TestErrors(t *testing.T) {
	enc, _ := New(3, 2)
	if err := enc.Encode(make([][]byte, 4)); !errors.Is(err, ErrShardCount) {
		t.Errorf("Encode wrong count: %v", err)
	}
	if err := enc.Encode([][]byte{{1}, {1, 2}, {1}, nil, nil}); !errors.Is(err, ErrShardSize) {
		t.Errorf("Encode uneven: %v", err)
	}
	if err := enc.Reconstruct([][]byte{{1}, {1, 2}, {1}, nil, nil}); !errors.Is(err, ErrShardSize) {
		t.Errorf("Reconstruct uneven: %v", err)
	}
	if _, err := enc.Split(nil); !errors.Is(err, ErrShortData) {
		t.Errorf("Split empty: %v", err)
	}
	shards, _ := enc.Split([]byte("abc"))
	var out bytes.Buffer
	if err := enc.Join(&out, shards, 10); !errors.Is(err, ErrShortData) {
		t.Errorf("Join too long: %v", err)
	}
}

func BenchmarkEncode(b *testing.B) {
	enc, _ := New(10, 4)
	data := make([]byte, 10<<20)
	shards, _ := enc.Split(data)
	b.SetBytes(int64(len(data)))
	for b.Loop() {
		_ = enc.Encode(shards)
	}
}

func BenchmarkReconstruct(b *testing.B) {
	enc, _ := New(10, 4)
	data := make([]byte, 10<<20)
	shards, _ := enc.Split(data)
	_ = enc.Encode(shards)
	b.SetBytes(int64(len(data)))
	for b.Loop() {
		shards[0], shards[5], shards[11] = shards[0][:0], shards[5][:0], shards[11][:0]
		_ = enc.Reconstruct(shards)
	}
}

func cloneShards(s [][]byte) [][]byte {
	out := make([][]byte, len(s))
	for i := range s {
		out[i] = bytes.Clone(s[i])
	}
	return out
}

// BenchmarkSteps60MiB times each step of the round trip on a 60 MiB payload;
// see benchSteps. For more reliable figures, repeat the run:
//
//	go test -run '^$' -bench Steps60MiB -count 5 .
func BenchmarkSteps60MiB(b *testing.B) { benchSteps(b, 60<<20) }

// BenchmarkStepsBySize runs the same per-step benchmarks for payloads from
// 1 MiB to 128 MiB, to show how each step scales with size:
//
//	go test -run '^$' -bench StepsBySize -count 3 .
func BenchmarkStepsBySize(b *testing.B) {
	for _, mib := range []int{1, 4, 16, 64, 128} {
		b.Run(fmt.Sprintf("%dMiB", mib), func(b *testing.B) { benchSteps(b, mib<<20) })
	}
}

// benchSteps times each step of the round trip on a payload of the given size
// with 10 data + 4 parity shards, one sub-benchmark per step: Split,
// SplitInto, Encode, Verify, Reconstruct (missing shards are nil, so Reconstruct
// allocates them, as in normal use), ReconstructReuse (missing shards keep
// their buffers), Join and AppendJoin. Each sub-benchmark does its setup
// outside the timed loop and runs its step many times; the testing package
// reports the mean time per run (ns/op, plus ms/op) and throughput (MB/s).
func benchSteps(b *testing.B, size int) {
	const (
		dataShards   = 10
		parityShards = 4
	)
	enc, err := New(dataShards, parityShards)
	if err != nil {
		b.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(60, 60))
	data := make([]byte, size)
	for i := 0; i+8 <= len(data); i += 8 {
		binary.LittleEndian.PutUint64(data[i:], rng.Uint64())
	}

	b.Run("Split", func(b *testing.B) {
		b.SetBytes(int64(size))
		for b.Loop() {
			if _, err := enc.Split(data); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
	})

	b.Run("SplitInto", func(b *testing.B) {
		buf := make([]byte, enc.ShardSize(size)*enc.TotalShards())
		b.SetBytes(int64(size))
		for b.Loop() {
			if _, err := enc.SplitInto(buf, data); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
	})

	b.Run("Encode", func(b *testing.B) {
		shards, _ := enc.Split(data)
		b.SetBytes(int64(size))
		for b.Loop() {
			if err := enc.Encode(shards); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
	})

	b.Run("Verify", func(b *testing.B) {
		shards, _ := enc.Split(data)
		if err := enc.Encode(shards); err != nil {
			b.Fatal(err)
		}
		b.SetBytes(int64(size))
		for b.Loop() {
			if ok, err := enc.Verify(shards); !ok || err != nil {
				b.Fatal("verify failed", err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
	})

	b.Run("Reconstruct", func(b *testing.B) {
		orig, _ := enc.Split(data)
		if err := enc.Encode(orig); err != nil {
			b.Fatal(err)
		}
		shards := make([][]byte, len(orig))
		b.SetBytes(int64(size))
		for b.Loop() {
			copy(shards, orig)
			for i := range parityShards {
				shards[i] = nil
			}
			if err := enc.Reconstruct(shards); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
	})

	b.Run("ReconstructReuse", func(b *testing.B) {
		shards, _ := enc.Split(data)
		if err := enc.Encode(shards); err != nil {
			b.Fatal(err)
		}
		want := sha256.Sum256(data)
		b.SetBytes(int64(size))
		for b.Loop() {
			// Lose as many data shards as there is parity: the worst case,
			// since every lost shard must be solved for via the inverted
			// matrix. Reslicing to length 0 marks them missing while letting
			// Reconstruct reuse their buffers, so the loop does not allocate.
			for i := range parityShards {
				shards[i] = shards[i][:0]
			}
			if err := enc.Reconstruct(shards); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")

		// Untimed sanity check that the timed work produced the right data.
		h := sha256.New()
		if err := enc.Join(h, shards, len(data)); err != nil {
			b.Fatal(err)
		}
		if !bytes.Equal(h.Sum(nil), want[:]) {
			b.Fatal("reconstructed data does not match original")
		}
	})

	b.Run("Join", func(b *testing.B) {
		shards, _ := enc.Split(data)
		var out bytes.Buffer
		out.Grow(size)
		b.SetBytes(int64(size))
		for b.Loop() {
			out.Reset()
			if err := enc.Join(&out, shards, size); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
		if !bytes.Equal(out.Bytes(), data) {
			b.Fatal("joined data does not match original")
		}
	})

	b.Run("AppendJoin", func(b *testing.B) {
		shards, _ := enc.Split(data)
		dst := make([]byte, 0, size)
		b.SetBytes(int64(size))
		for b.Loop() {
			var err error
			if dst, err = enc.AppendJoin(dst[:0], shards, size); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/op")
		if !bytes.Equal(dst, data) {
			b.Fatal("joined data does not match original")
		}
	})
}

// TestSIMDMatchesGeneric checks the SIMD kernels against the pure-Go code for
// many shard counts, coefficients and lengths, including lengths that are not
// multiples of the 64-byte block, and lengths big enough to use goroutines.
// Output counts 1-9 cover every kernel width and multi-pass grouping.
func TestSIMDMatchesGeneric(t *testing.T) {
	if !hasSIMD {
		t.Skip("no SIMD kernels on this platform or build")
	}
	defer func() { useSIMD = true }()

	rng := rand.New(rand.NewPCG(7, 7))
	sizes := []int{1, 63, 64, 65, 127, 128, 1000, chunkSize - 1, chunkSize + 65, 3*minBytesPerWorker + 129}
	for _, k := range []int{1, 2, 3, 10, 17} {
		for _, size := range sizes {
			for _, m := range []int{1, 2, 3, 4, 5, 9} {
				rows := newMatrix(m, k)
				for r := range rows {
					for c := range rows[r] {
						rows[r][c] = byte(rng.Uint32())
					}
				}
				rows[0][0] = 0 // make sure 0 and 1 coefficients are covered
				if k > 1 {
					rows[0][1] = 1
				}
				inputs := make([][]byte, k)
				for i := range inputs {
					inputs[i] = make([]byte, size)
					for j := range inputs[i] {
						inputs[i][j] = byte(rng.Uint32())
					}
				}
				run := func(simd bool) [][]byte {
					useSIMD = simd
					outs := make([][]byte, m)
					for i := range outs {
						outs[i] = make([]byte, size)
						for j := range outs[i] {
							outs[i][j] = 0xAA // must be overwritten, not XORed into
						}
					}
					codeShards(rows, nil, inputs, outs, 0)
					return outs
				}
				want, got := run(false), run(true)
				for i := range want {
					if !bytes.Equal(want[i], got[i]) {
						t.Fatalf("k=%d m=%d size=%d: output %d differs", k, m, size, i)
					}
				}
			}
		}
	}
}

// TestMaxGoroutines checks that limiting goroutines does not change results.
func TestMaxGoroutines(t *testing.T) {
	data := make([]byte, 10*(4*minBytesPerWorker+100))
	rng := rand.New(rand.NewPCG(3, 3))
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	var want [][]byte
	for _, n := range []int{0, 1, 2, 3, 64, -5} {
		enc, err := New(10, 4, WithMaxGoroutines(n))
		if err != nil {
			t.Fatal(err)
		}
		if enc.maxGoroutines != max(n, 0) {
			t.Fatalf("WithMaxGoroutines(%d): maxGoroutines = %d", n, enc.maxGoroutines)
		}
		shards, _ := enc.Split(data)
		if err := enc.Encode(shards); err != nil {
			t.Fatal(err)
		}
		if want == nil {
			want = cloneShards(shards)
		}
		for i := range shards {
			if !bytes.Equal(shards[i], want[i]) {
				t.Fatalf("WithMaxGoroutines(%d): shard %d differs", n, i)
			}
		}
		shards[0], shards[5], shards[11] = nil, nil, nil
		if err := enc.Reconstruct(shards); err != nil {
			t.Fatal(err)
		}
		for i := range shards {
			if !bytes.Equal(shards[i], want[i]) {
				t.Fatalf("WithMaxGoroutines(%d): reconstructed shard %d differs", n, i)
			}
		}
	}
}

// BenchmarkPipeline60MiB times the full round trip on 60 MiB with 10 data + 4
// parity shards: Split, Encode, lose 4 data shards, Reconstruct, Join. Besides
// the total, it reports the time spent in each phase per run (split-ms,
// encode-ms, reconstruct-ms, join-ms).
//
//	go test -run '^$' -bench Pipeline60MiB -count 5 .
func BenchmarkPipeline60MiB(b *testing.B) {
	const size = 60 << 20
	enc, err := New(10, 4)
	if err != nil {
		b.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(60, 61))
	data := make([]byte, size)
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	var out bytes.Buffer
	out.Grow(size)

	var tSplit, tEncode, tRecon, tJoin time.Duration
	b.SetBytes(size)
	for b.Loop() {
		t0 := time.Now()
		shards, err := enc.Split(data)
		if err != nil {
			b.Fatal(err)
		}
		t1 := time.Now()
		if err := enc.Encode(shards); err != nil {
			b.Fatal(err)
		}
		t2 := time.Now()
		for i := range 4 {
			shards[i] = nil
		}
		if err := enc.Reconstruct(shards); err != nil {
			b.Fatal(err)
		}
		t3 := time.Now()
		out.Reset()
		if err := enc.Join(&out, shards, size); err != nil {
			b.Fatal(err)
		}
		t4 := time.Now()
		tSplit += t1.Sub(t0)
		tEncode += t2.Sub(t1)
		tRecon += t3.Sub(t2)
		tJoin += t4.Sub(t3)
	}
	perOp := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 / float64(b.N) }
	b.ReportMetric(perOp(tSplit), "split-ms")
	b.ReportMetric(perOp(tEncode), "encode-ms")
	b.ReportMetric(perOp(tRecon), "reconstruct-ms")
	b.ReportMetric(perOp(tJoin), "join-ms")
	if !bytes.Equal(out.Bytes(), data) {
		b.Fatal("round trip changed the data")
	}
}

// TestSplitIntoAppendJoin round-trips payloads of several sizes through
// SplitInto and AppendJoin, reusing one dirty buffer, so stale bytes would show
// up if the padding were not cleared.
func TestSplitIntoAppendJoin(t *testing.T) {
	enc, _ := New(10, 4)
	rng := rand.New(rand.NewPCG(9, 9))
	buf := make([]byte, 0, 32<<20)
	var dst []byte
	for _, size := range []int{1, 9, 10, 11, 1000, 3<<20 + 7, 2<<20 + 3, 5} {
		data := make([]byte, size)
		for i := range data {
			data[i] = byte(rng.Uint32())
		}
		dirty := buf[:cap(buf)]
		for i := range dirty {
			dirty[i] = 0xEE
		}

		shards, err := enc.SplitInto(buf, data)
		if err != nil {
			t.Fatal(err)
		}
		if len(shards[0]) != enc.ShardSize(size) {
			t.Fatalf("size %d: shard size %d, want %d", size, len(shards[0]), enc.ShardSize(size))
		}
		if &shards[0][0] != &dirty[0] {
			t.Fatalf("size %d: SplitInto did not reuse buf", size)
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatal(err)
		}
		// The result must match the plain Split path exactly, padding included.
		want, _ := enc.Split(data)
		if err := enc.Encode(want); err != nil {
			t.Fatal(err)
		}
		for i := range want {
			if !bytes.Equal(shards[i], want[i]) {
				t.Fatalf("size %d: shard %d differs from Split", size, i)
			}
		}

		shards[1], shards[7], shards[12] = nil, nil, nil
		if err := enc.Reconstruct(shards); err != nil {
			t.Fatal(err)
		}
		prefix := []byte("prefix")
		dst = append(dst[:0], prefix...)
		dst, err = enc.AppendJoin(dst, shards, size)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(dst[:len(prefix)], prefix) || !bytes.Equal(dst[len(prefix):], data) {
			t.Fatalf("size %d: AppendJoin result differs", size)
		}
	}

	// A buffer that is too small is replaced, not overrun.
	small := make([]byte, 4)
	shards, err := enc.SplitInto(small, make([]byte, 100))
	if err != nil || len(shards) != 14 || len(shards[0]) != 10 {
		t.Fatalf("SplitInto with small buf: %v, %d shards", err, len(shards))
	}

	if _, err := enc.SplitInto(nil, nil); !errors.Is(err, ErrShortData) {
		t.Errorf("SplitInto empty: %v", err)
	}
	if _, err := enc.AppendJoin(nil, shards, 101); !errors.Is(err, ErrShortData) {
		t.Errorf("AppendJoin too long: %v", err)
	}
	shards[3] = nil
	if _, err := enc.AppendJoin(nil, shards, 10); !errors.Is(err, ErrTooFewShards) {
		t.Errorf("AppendJoin missing shard: %v", err)
	}
}

// TestNonTemporalKernels checks the non-temporal AVX2 kernels against the
// pure-Go code, with outputs both 32-byte aligned (NT kernels used) and
// misaligned (regular kernels used).
func TestNonTemporalKernels(t *testing.T) {
	if simdKernelsNT[1] == nil || !hasSIMD {
		t.Skip("no non-temporal kernels on this platform or build")
	}
	defer func(old int) { ntMinShardSize, useSIMD = old, true }(ntMinShardSize)
	ntMinShardSize = 0

	rng := rand.New(rand.NewPCG(11, 11))
	const k, size = 10, 3*chunkSize + 200
	inputs := make([][]byte, k)
	for i := range inputs {
		inputs[i] = make([]byte, size)
		for j := range inputs[i] {
			inputs[i][j] = byte(rng.Uint32())
		}
	}
	for _, m := range []int{1, 2, 3, 4, 7} {
		rows := newMatrix(m, k)
		for r := range rows {
			for c := range rows[r] {
				rows[r][c] = byte(rng.Uint32())
			}
		}
		for _, misalign := range []int{0, 1, 16} {
			run := func(simd bool) [][]byte {
				useSIMD = simd
				outs := make([][]byte, m)
				for i := range outs {
					outs[i] = aligned(size + misalign)[misalign:]
					for j := range outs[i] {
						outs[i][j] = 0xAA
					}
				}
				if simd && useNT(outs[:min(m, maxOutputsPerPass)], 0) != (misalign == 0) {
					t.Fatalf("m=%d misalign=%d: useNT = %v", m, misalign, !(misalign == 0))
				}
				codeShards(rows, nil, inputs, outs, 0)
				return outs
			}
			want, got := run(false), run(true)
			for i := range want {
				if !bytes.Equal(want[i], got[i]) {
					t.Fatalf("m=%d misalign=%d: output %d differs", m, misalign, i)
				}
			}
		}
	}
}

// aligned returns a zeroed slice of length n whose first byte is 64-byte
// aligned.
func aligned(n int) []byte {
	b := make([]byte, n+63)
	off := (64 - int(uintptr(unsafe.Pointer(&b[0]))%64)) % 64
	return b[off : off+n : off+n]
}

func TestShardSize(t *testing.T) {
	enc, _ := New(10, 4)
	for _, tc := range []struct{ dataLen, want int }{
		{1, 1},
		{10, 1},
		{11, 2},
		{10 * 1000, 1000}, // small: exact, no rounding
		{10*alignShardsFrom - 1, alignShardsFrom},      // reaches the threshold, already aligned
		{10*alignShardsFrom + 1, alignShardsFrom + 64}, // rounded up to 64
		{10 * (alignShardsFrom + 100), alignShardsFrom + 128},
	} {
		if got := enc.ShardSize(tc.dataLen); got != tc.want {
			t.Errorf("ShardSize(%d) = %d, want %d", tc.dataLen, got, tc.want)
		}
	}
	// Large shards from Split are all 64-byte aligned.
	shards, _ := enc.Split(make([]byte, 10*alignShardsFrom+12345))
	for i, s := range shards {
		if uintptr(unsafe.Pointer(&s[0]))%64 != 0 {
			t.Errorf("shard %d not 64-byte aligned", i)
		}
	}
}

func TestParallelGather(t *testing.T) {
	srcs := [][]byte{make([]byte, 3<<20+5), make([]byte, 17), make([]byte, 2<<20+1), make([]byte, 1<<20)}
	var all []byte
	for i, s := range srcs {
		for j := range s {
			s[j] = byte(i*31 + j)
		}
		all = append(all, s...)
	}
	for _, n := range []int{0, 1, 3<<20 + 5, 3<<20 + 22, 5<<20 + 100, len(all)} {
		for _, g := range []int{0, 1, 3} {
			dst := make([]byte, n)
			parallelGather(dst, srcs, g)
			if !bytes.Equal(dst, all[:n]) {
				t.Fatalf("n=%d goroutines=%d: wrong result", n, g)
			}
		}
	}
}

// TestVerifyLarge flips single bytes at many positions in large shards, which
// Verify processes in chunks on several goroutines, and checks that every
// flip is detected and that clean shards verify.
func TestVerifyLarge(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	data := make([]byte, 10*(5*minBytesPerWorker+77))
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	for _, g := range []int{0, 1, 3} {
		enc, _ := New(10, 4, WithMaxGoroutines(g))
		shards, _ := enc.Split(data)
		if err := enc.Encode(shards); err != nil {
			t.Fatal(err)
		}
		size := len(shards[0])
		for _, shard := range []int{0, 9, 10, 13} {
			for _, pos := range []int{0, 1, chunkSize - 1, chunkSize, 3*minBytesPerWorker + 5, size - 64, size - 1} {
				if ok, err := enc.Verify(shards); !ok || err != nil {
					t.Fatalf("g=%d: clean shards failed to verify: %v", g, err)
				}
				shards[shard][pos] ^= 0x01
				if ok, err := enc.Verify(shards); ok || err != nil {
					t.Fatalf("g=%d: flip in shard %d at %d not detected (ok=%v, err=%v)", g, shard, pos, ok, err)
				}
				shards[shard][pos] ^= 0x01
			}
		}
	}
}

// TestConcurrentReconstruct reconstructs many erasure patterns from several
// goroutines sharing one Encoder, exercising the decode-plan cache under
// concurrency (run with -race).
func TestConcurrentReconstruct(t *testing.T) {
	enc, _ := New(10, 4)
	data := make([]byte, 10*1000)
	for i := range data {
		data[i] = byte(i * 13)
	}
	orig, _ := enc.Split(data)
	if err := enc.Encode(orig); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Go(func() {
			rng := rand.New(rand.NewPCG(uint64(g), 1))
			for range 300 {
				shards := slices.Clone(orig)
				for _, i := range rng.Perm(14)[:1+rng.IntN(4)] {
					shards[i] = nil
				}
				if err := enc.Reconstruct(shards); err != nil {
					t.Error(err)
					return
				}
				for i := range shards {
					if !bytes.Equal(shards[i], orig[i]) {
						t.Errorf("shard %d differs", i)
						return
					}
				}
			}
		})
	}
	wg.Wait()
	enc.plansMu.RLock()
	n := len(enc.plans)
	enc.plansMu.RUnlock()
	if n == 0 || n > maxCachedPlans {
		t.Fatalf("cache holds %d plans, want 1..%d", n, maxCachedPlans)
	}
}
