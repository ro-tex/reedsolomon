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
// in chunks keeps the input and output slices in cache when shards are large.
const chunkSize = 32 * 1024

// Encoder computes parity shards and reconstructs missing shards for a fixed
// number of data and parity shards.
type Encoder struct {
	dataShards   int
	parityShards int
	// matrix is the (data+parity) x data encoding matrix. Row i, multiplied
	// by the vector of data shards, gives shard i.
	matrix matrix
}

// New returns an Encoder for dataShards data shards and parityShards parity
// shards. dataShards must be at least 1, parityShards at least 0, and their
// sum at most MaxShards.
func New(dataShards, parityShards int) (*Encoder, error) {
	if dataShards < 1 || parityShards < 0 || dataShards+parityShards > MaxShards {
		return nil, fmt.Errorf("%w: data=%d parity=%d", ErrInvalidShardCount, dataShards, parityShards)
	}
	return &Encoder{
		dataShards:   dataShards,
		parityShards: parityShards,
		matrix:       buildEncodingMatrix(dataShards, parityShards),
	}, nil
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
	codeShards(e.matrix[e.dataShards:], shards[:e.dataShards], shards[e.dataShards:])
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
	codeShards(e.matrix[e.dataShards:], shards[:e.dataShards], expected)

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
		codeShards(rows, inputs, outputs)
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
	codeShards(rows, shards[:e.dataShards], outputs)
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
// All inputs and outputs must have the same length.
func codeShards(rows matrix, inputs, outputs [][]byte) {
	if len(outputs) == 0 {
		return
	}
	size := len(inputs[0])
	for start := 0; start < size; start += chunkSize {
		end := min(start+chunkSize, size)
		for r, out := range outputs {
			row := rows[r]
			o := out[start:end]
			mulSlice(row[0], inputs[0][start:end], o)
			for c := 1; c < len(inputs); c++ {
				mulSliceXor(row[c], inputs[c][start:end], o)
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
