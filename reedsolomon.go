// Package reedsolomon implements systematic Reed-Solomon erasure coding over
// GF(2^8).
//
// Data is split into k data shards, and m parity shards are computed from
// them. The original data can be rebuilt from any k of the k+m shards, so up
// to m shards may be lost. "Systematic" means the data shards hold the
// original bytes unchanged; only the parity shards are computed.
//
// Typical use:
//
//	enc, _ := reedsolomon.New(4, 2)    // 4 data + 2 parity shards
//	shards, _ := enc.Split(data)       // data shards + empty parity shards
//	_ = enc.Encode(shards)             // fill in parity
//	// ... store shards in different places; some get lost (set to nil) ...
//	_ = enc.Reconstruct(shards)        // rebuild the missing ones
//	_ = enc.Join(w, shards, len(data)) // write the original data
//
// The code is an erasure code: it recovers shards that are known to be
// missing. It does not locate corrupted bytes inside a shard. Use Verify to
// detect that the shards are inconsistent, and per-shard checksums if you need
// to know which shard is bad.
//
// An Encoder is immutable after New and safe for concurrent use.
package reedsolomon

import (
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
)

// MaxShards is the largest total number of shards (data + parity) supported.
// It is limited by the size of the field GF(2^8).
const MaxShards = 256

var (
	// ErrInvalidShardCount is returned by New for unusable shard counts.
	ErrInvalidShardCount = errors.New("reedsolomon: invalid number of shards")
	// ErrShardCount is returned when a shard slice does not have exactly
	// DataShards()+ParityShards() entries.
	ErrShardCount = errors.New("reedsolomon: wrong number of shards")
	// ErrShardSize is returned when shards are not all the same length.
	ErrShardSize = errors.New("reedsolomon: shards differ in size")
	// ErrShardNoData is returned when no shard holds any data.
	ErrShardNoData = errors.New("reedsolomon: no shard data")
	// ErrTooFewShards is returned when fewer than DataShards() shards are
	// present, so reconstruction is impossible.
	ErrTooFewShards = errors.New("reedsolomon: too few shards to reconstruct")
	// ErrShortData is returned when there is not enough data to split or join.
	ErrShortData = errors.New("reedsolomon: not enough data")
)

// chunkSize is how many bytes of each shard are processed per pass. Working
// in chunks keeps the input slices in cache while every output is computed
// from them. It must be a multiple of 64, the SIMD kernels' block size.
const chunkSize = 8 * 1024

// minBytesPerWorker is the smallest slice of each shard worth handing to its
// own goroutine; below it, the goroutine overhead outweighs the gain.
const minBytesPerWorker = 64 * 1024

// Encoder computes parity shards and reconstructs missing shards for a fixed
// number of data and parity shards.
type Encoder struct {
	dataShards   int
	parityShards int
	// matrix is the (data+parity) x data encoding matrix. Row i, multiplied
	// by the vector of data shards, gives shard i.
	matrix matrix
	// parityTables are the SIMD lookup tables for the parity rows of
	// matrix, built once since every Encode uses them. Nil without SIMD.
	parityTables [][]byte
	// maxGoroutines caps how many goroutines one call may use; 0 means
	// GOMAXPROCS.
	maxGoroutines int
}

// An Option configures an Encoder; pass it to New.
type Option func(*Encoder)

// WithMaxGoroutines limits how many goroutines a single Encode, Verify or
// Reconstruct call may use. n = 1 does all work on the calling goroutine.
// n <= 0, the default, means runtime.GOMAXPROCS(0).
//
// Shards are only split between goroutines when each would get at least
// 64 KiB, so small shards always use one goroutine.
func WithMaxGoroutines(n int) Option {
	return func(e *Encoder) { e.maxGoroutines = max(n, 0) }
}

// New returns an Encoder for dataShards data shards and parityShards parity
// shards. dataShards must be at least 1, parityShards at least 0, and their
// sum at most MaxShards. Options are applied in order.
func New(dataShards, parityShards int, opts ...Option) (*Encoder, error) {
	if dataShards < 1 || parityShards < 0 || dataShards+parityShards > MaxShards {
		return nil, fmt.Errorf("%w: data=%d parity=%d", ErrInvalidShardCount, dataShards, parityShards)
	}
	m := buildEncodingMatrix(dataShards, parityShards)
	e := &Encoder{
		dataShards:   dataShards,
		parityShards: parityShards,
		matrix:       m,
		parityTables: buildTables(m[dataShards:]),
	}
	for _, opt := range opts {
		opt(e)
	}
	return e, nil
}

// DataShards returns the number of data shards.
func (e *Encoder) DataShards() int { return e.dataShards }

// ParityShards returns the number of parity shards.
func (e *Encoder) ParityShards() int { return e.parityShards }

// TotalShards returns DataShards() + ParityShards().
func (e *Encoder) TotalShards() int { return e.dataShards + e.parityShards }

// Encode computes the parity shards from the data shards.
//
// shards must have TotalShards() entries. The data shards (the first
// DataShards() entries) must all be non-empty and of equal length. Parity
// shards may be nil or empty, in which case they are allocated; otherwise they
// must have the same length as the data shards and are overwritten.
func (e *Encoder) Encode(shards [][]byte) error {
	if len(shards) != e.TotalShards() {
		return ErrShardCount
	}
	size := len(shards[0])
	if size == 0 {
		return ErrShardNoData
	}
	for _, s := range shards[:e.dataShards] {
		if len(s) != size {
			return ErrShardSize
		}
	}
	for i := e.dataShards; i < len(shards); i++ {
		switch len(shards[i]) {
		case size:
		case 0:
			shards[i] = allocShard(shards[i], size)
		default:
			return ErrShardSize
		}
	}
	codeShards(e.matrix[e.dataShards:], e.parityTables, shards[:e.dataShards], shards[e.dataShards:], e.maxGoroutines)
	return nil
}

// Verify reports whether the parity shards are consistent with the data
// shards. All shards must be present and of equal length.
func (e *Encoder) Verify(shards [][]byte) (bool, error) {
	if len(shards) != e.TotalShards() {
		return false, ErrShardCount
	}
	size := len(shards[0])
	if size == 0 {
		return false, ErrShardNoData
	}
	for _, s := range shards {
		if len(s) != size {
			return false, ErrShardSize
		}
	}
	if e.parityShards == 0 {
		return true, nil
	}

	expected := make([][]byte, e.parityShards)
	buf := make([]byte, e.parityShards*size)
	for i := range expected {
		expected[i] = buf[i*size : (i+1)*size]
	}
	codeShards(e.matrix[e.dataShards:], e.parityTables, shards[:e.dataShards], expected, e.maxGoroutines)

	for i, want := range expected {
		got := shards[e.dataShards+i]
		for j := range want {
			if want[j] != got[j] {
				return false, nil
			}
		}
	}
	return true, nil
}

// Reconstruct rebuilds every missing shard, data and parity.
//
// A shard is missing if its entry is nil or has length zero. Missing entries
// are replaced with newly allocated slices, unless the entry already has
// enough capacity, in which case its backing array is reused. Present shards
// must all have the same length. At least DataShards() shards must be present.
func (e *Encoder) Reconstruct(shards [][]byte) error {
	return e.reconstruct(shards, false)
}

// ReconstructData rebuilds only the missing data shards; missing parity
// shards are left untouched. This is cheaper than Reconstruct when you only
// need the original data back.
func (e *Encoder) ReconstructData(shards [][]byte) error {
	return e.reconstruct(shards, true)
}

func (e *Encoder) reconstruct(shards [][]byte, dataOnly bool) error {
	if len(shards) != e.TotalShards() {
		return ErrShardCount
	}

	size, present := 0, 0
	for _, s := range shards {
		if len(s) == 0 {
			continue
		}
		if size == 0 {
			size = len(s)
		} else if len(s) != size {
			return ErrShardSize
		}
		present++
	}
	if present == e.TotalShards() {
		return nil
	}
	if present < e.dataShards {
		return ErrTooFewShards
	}

	// Step 1: rebuild missing data shards.
	//
	// Pick any k present shards. They were produced by the corresponding k
	// rows of the encoding matrix applied to the data vector:
	//     sub * data = present
	// so
	//     data = sub^-1 * present.
	dataMissing := false
	for _, s := range shards[:e.dataShards] {
		if len(s) == 0 {
			dataMissing = true
			break
		}
	}
	if dataMissing {
		sub := make(matrix, 0, e.dataShards)
		inputs := make([][]byte, 0, e.dataShards)
		for i, s := range shards {
			if len(s) == 0 {
				continue
			}
			sub = append(sub, e.matrix[i])
			inputs = append(inputs, s)
			if len(sub) == e.dataShards {
				break
			}
		}
		inv, err := sub.invert()
		if err != nil {
			// Cannot happen for a Cauchy-based matrix; report it rather
			// than produce garbage.
			return err
		}

		var rows matrix
		var outputs [][]byte
		for i := 0; i < e.dataShards; i++ {
			if len(shards[i]) == 0 {
				shards[i] = allocShard(shards[i], size)
				rows = append(rows, inv[i])
				outputs = append(outputs, shards[i])
			}
		}
		codeShards(rows, nil, inputs, outputs, e.maxGoroutines)
	}

	if dataOnly {
		return nil
	}

	// Step 2: all data is now present; recompute missing parity directly.
	var rows matrix
	var outputs [][]byte
	for i := e.dataShards; i < e.TotalShards(); i++ {
		if len(shards[i]) == 0 {
			shards[i] = allocShard(shards[i], size)
			rows = append(rows, e.matrix[i])
			outputs = append(outputs, shards[i])
		}
	}
	codeShards(rows, nil, shards[:e.dataShards], outputs, e.maxGoroutines)
	return nil
}

// Split divides data into DataShards() equally sized shards, padding the last
// one with zeros, and appends ParityShards() zeroed parity shards ready for
// Encode. All shards share a single allocation; data itself is not modified
// or retained.
//
// Remember len(data): Join needs it to strip the padding.
func (e *Encoder) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	perShard := (len(data) + e.dataShards - 1) / e.dataShards
	buf := make([]byte, perShard*e.TotalShards())
	copy(buf, data)

	shards := make([][]byte, e.TotalShards())
	for i := range shards {
		shards[i] = buf[i*perShard : (i+1)*perShard : (i+1)*perShard]
	}
	return shards, nil
}

// Join writes the first outSize bytes of the concatenated data shards to dst.
// It is the inverse of Split. All data shards must be present; call
// Reconstruct or ReconstructData first if some are missing.
func (e *Encoder) Join(dst io.Writer, shards [][]byte, outSize int) error {
	if len(shards) < e.dataShards {
		return ErrShardCount
	}
	shards = shards[:e.dataShards]

	total := 0
	for _, s := range shards {
		if len(s) == 0 {
			return ErrTooFewShards
		}
		total += len(s)
	}
	if total < outSize {
		return ErrShortData
	}

	remaining := outSize
	for _, s := range shards {
		if remaining == 0 {
			break
		}
		if len(s) > remaining {
			s = s[:remaining]
		}
		n, err := dst.Write(s)
		if err != nil {
			return err
		}
		remaining -= n
	}
	return nil
}

// codeShards computes outputs[r] = sum_c rows[r][c] * inputs[c] for every r.
// All inputs and outputs must have the same length. tables, if not nil, must
// be buildTables(rows); it is built here when needed and not supplied.
//
// Large shards are split into ranges processed by up to maxGoroutines
// goroutines (0 means GOMAXPROCS).
func codeShards(rows matrix, tables [][]byte, inputs, outputs [][]byte, maxGoroutines int) {
	if len(outputs) == 0 {
		return
	}
	if useSIMD && tables == nil {
		tables = buildTables(rows)
	}
	size := len(inputs[0])

	if maxGoroutines <= 0 {
		maxGoroutines = runtime.GOMAXPROCS(0)
	}
	workers := min(maxGoroutines, size/minBytesPerWorker)
	if workers <= 1 {
		codeRange(rows, tables, inputs, outputs, 0, size)
		return
	}
	// Give each goroutine a whole number of chunks.
	per := (size + workers - 1) / workers
	per = (per + chunkSize - 1) / chunkSize * chunkSize
	var wg sync.WaitGroup
	for start := 0; start < size; start += per {
		end := min(start+per, size)
		wg.Go(func() { codeRange(rows, tables, inputs, outputs, start, end) })
	}
	wg.Wait()
}

// codeRange does the work of codeShards for bytes [start, end) of each shard.
func codeRange(rows matrix, tables [][]byte, inputs, outputs [][]byte, start, end int) {
	for cs := start; cs < end; cs += chunkSize {
		ce := min(cs+chunkSize, end)
		i := cs
		if useSIMD {
			if n := (ce - cs) &^ 63; n > 0 {
				for g, t := range tables {
					outs := outputs[g*maxOutputsPerPass : min((g+1)*maxOutputsPerPass, len(outputs))]
					simdKernels[len(outs)](t, inputs, outs, cs, n)
				}
				i += n
			}
		}
		if i == ce {
			continue
		}
		// Pure Go: every byte without SIMD, otherwise the last < 64 bytes.
		for r, out := range outputs {
			row := rows[r]
			o := out[i:ce]
			mulSlice(row[0], inputs[0][i:ce], o)
			for c := 1; c < len(inputs); c++ {
				mulSliceXor(row[c], inputs[c][i:ce], o)
			}
		}
	}
}

// allocShard returns a slice of length size, reusing s's backing array when it
// is large enough.
func allocShard(s []byte, size int) []byte {
	if cap(s) >= size {
		return s[:size]
	}
	return make([]byte, size)
}
