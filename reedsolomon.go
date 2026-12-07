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
	"bytes"
	"errors"
	"fmt"
	"io"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"unsafe"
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
const minBytesPerWorker = 32 * 1024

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

	// plans caches a decodePlan per pattern of missing shards, so repeated
	// reconstructions skip the matrix inversion and table building.
	plansMu sync.RWMutex
	plans   map[shardMask]*decodePlan
}

// maxCachedPlans bounds how many decode plans an Encoder keeps. Patterns
// beyond it are still decoded, just without caching.
const maxCachedPlans = 256

// shardMask has bit i set when shard i is missing.
type shardMask [MaxShards / 64]uint64

// decodePlan is everything Reconstruct needs for one pattern of missing
// shards, apart from the shard data itself.
type decodePlan struct {
	inputs        []int    // indexes of the DataShards() present shards read
	missingData   []int    // indexes of missing data shards
	dataRows      matrix   // rows of the inverted matrix that rebuild them
	dataTables    [][]byte // SIMD tables for dataRows
	missingParity []int    // indexes of missing parity shards
	parityRows    matrix   // rows of the encoding matrix that rebuild them
	parityTables  [][]byte // SIMD tables for parityRows
}

// plan returns the decode plan for the missing shards in mask, from the
// cache when possible.
func (e *Encoder) plan(mask shardMask) (*decodePlan, error) {
	e.plansMu.RLock()
	p := e.plans[mask]
	e.plansMu.RUnlock()
	if p != nil {
		return p, nil
	}

	p = &decodePlan{}
	sub := make(matrix, 0, e.dataShards)
	for i := 0; i < e.TotalShards() && len(sub) < e.dataShards; i++ {
		if !mask.has(i) {
			sub = append(sub, e.matrix[i])
			p.inputs = append(p.inputs, i)
		}
	}
	for i := range e.dataShards {
		if mask.has(i) {
			p.missingData = append(p.missingData, i)
		}
	}
	if len(p.missingData) > 0 {
		// The chosen present shards were produced by the corresponding rows
		// of the encoding matrix applied to the data vector:
		//     sub * data = present
		// so
		//     data = sub^-1 * present.
		inv, err := sub.invert()
		if err != nil {
			// Cannot happen for a Cauchy-based matrix; report it rather
			// than produce garbage.
			return nil, err
		}
		for _, i := range p.missingData {
			p.dataRows = append(p.dataRows, inv[i])
		}
		p.dataTables = buildTables(p.dataRows)
	}
	for i := e.dataShards; i < e.TotalShards(); i++ {
		if mask.has(i) {
			p.missingParity = append(p.missingParity, i)
			p.parityRows = append(p.parityRows, e.matrix[i])
		}
	}
	p.parityTables = buildTables(p.parityRows)

	e.plansMu.Lock()
	if e.plans == nil {
		e.plans = make(map[shardMask]*decodePlan)
	}
	if len(e.plans) < maxCachedPlans {
		e.plans[mask] = p
	}
	e.plansMu.Unlock()
	return p, nil
}

func (m *shardMask) set(i int)     { m[i/64] |= 1 << (i % 64) }
func (m shardMask) has(i int) bool { return m[i/64]&(1<<(i%64)) != 0 }

// An Option configures an Encoder; pass it to New.
type Option func(*Encoder)

// WithMaxGoroutines limits how many goroutines a single Encode, Verify or
// Reconstruct call may use. n = 1 does all work on the calling goroutine.
// n <= 0, the default, means runtime.GOMAXPROCS(0).
//
// Shards are only split between goroutines when each would get at least
// 32 KiB, so small shards always use one goroutine.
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

	// Recompute the parity a chunk at a time into small pooled buffers and
	// compare as we go, rather than computing all of it into a new
	// parity-sized buffer. Stop everywhere at the first mismatch.
	rows := e.matrix[e.dataShards:]
	tables := e.parityTables
	if useSIMD && tables == nil {
		tables = buildTables(rows)
	}
	data, parity := shards[:e.dataShards], shards[e.dataShards:]
	var mismatch atomic.Bool
	forRanges(size, e.maxGoroutines, func(start, end int) {
		sc := getScratch(e.dataShards, e.parityShards)
		defer putScratch(sc)
		for cs := start; cs < end && !mismatch.Load(); cs += chunkSize {
			ce := min(cs+chunkSize, end)
			for j, d := range data {
				sc.ins[j] = d[cs:ce]
			}
			for o := range sc.outs {
				sc.outs[o] = sc.outs[o][:ce-cs]
			}
			codeRange(rows, tables, sc.ins, sc.outs, 0, ce-cs)
			for o, want := range sc.outs {
				if !bytes.Equal(want, parity[o][cs:ce]) {
					mismatch.Store(true)
					return
				}
			}
		}
	})
	return !mismatch.Load(), nil
}

// scratch holds per-goroutine buffers for Verify: one chunk of each parity
// shard, and slice headers for the current chunk of each data shard.
type scratch struct {
	buf  []byte
	outs [][]byte
	ins  [][]byte
}

var scratchPool sync.Pool

// getScratch returns a scratch with m chunk-sized outputs and room for k
// input headers, reusing pooled memory when possible.
func getScratch(k, m int) *scratch {
	sc, _ := scratchPool.Get().(*scratch)
	if sc == nil {
		sc = new(scratch)
	}
	if cap(sc.buf) < m*chunkSize {
		sc.buf = make([]byte, m*chunkSize)
	}
	sc.outs = slices.Grow(sc.outs[:0], m)[:m]
	for o := range sc.outs {
		sc.outs[o] = sc.buf[o*chunkSize : (o+1)*chunkSize : (o+1)*chunkSize]
	}
	sc.ins = slices.Grow(sc.ins[:0], k)[:k]
	return sc
}

// putScratch returns sc to the pool, first dropping its references to the
// caller's shards so the pool does not keep them alive.
func putScratch(sc *scratch) {
	clear(sc.ins)
	scratchPool.Put(sc)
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

	var mask shardMask
	for i, sh := range shards {
		if len(sh) == 0 {
			mask.set(i)
		}
	}
	p, err := e.plan(mask)
	if err != nil {
		return err
	}

	// Step 1: rebuild missing data shards from DataShards() present ones.
	if len(p.missingData) > 0 {
		inputs := make([][]byte, len(p.inputs))
		for j, i := range p.inputs {
			inputs[j] = shards[i]
		}
		outputs := make([][]byte, len(p.missingData))
		for j, i := range p.missingData {
			shards[i] = allocShard(shards[i], size)
			outputs[j] = shards[i]
		}
		codeShards(p.dataRows, p.dataTables, inputs, outputs, e.maxGoroutines)
	}
	if dataOnly || len(p.missingParity) == 0 {
		return nil
	}

	// Step 2: all data is now present; recompute missing parity directly.
	outputs := make([][]byte, len(p.missingParity))
	for j, i := range p.missingParity {
		shards[i] = allocShard(shards[i], size)
		outputs[j] = shards[i]
	}
	codeShards(p.parityRows, p.parityTables, shards[:e.dataShards], outputs, e.maxGoroutines)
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
	perShard := e.ShardSize(len(data))
	buf := make([]byte, perShard*e.TotalShards())
	copy(buf, data)

	shards := make([][]byte, e.TotalShards())
	for i := range shards {
		shards[i] = buf[i*perShard : (i+1)*perShard : (i+1)*perShard]
	}
	return shards, nil
}

// SplitInto is like Split, but builds the shards in buf when cap(buf) is at
// least ShardSize(len(data)) * TotalShards(), so no new memory is allocated
// for them; otherwise it allocates as Split does. Large data is copied using
// several goroutines (see WithMaxGoroutines).
//
// Use it to split many payloads with one reused buffer. Unlike Split, the
// parity shards are not zeroed when buf is reused: their contents are
// unspecified until Encode overwrites them. The shards alias buf.
func (e *Encoder) SplitInto(buf, data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	perShard := e.ShardSize(len(data))
	total := perShard * e.TotalShards()
	if cap(buf) < total {
		buf = make([]byte, total)
	}
	buf = buf[:total]
	parallelCopy(buf, data, e.maxGoroutines)
	clear(buf[len(data) : perShard*e.dataShards]) // padding in the last data shard

	shards := make([][]byte, e.TotalShards())
	for i := range shards {
		shards[i] = buf[i*perShard : (i+1)*perShard : (i+1)*perShard]
	}
	return shards, nil
}

// ShardSize returns the size of each shard that Split and SplitInto produce
// for dataLen bytes of data: dataLen / DataShards(), rounded up. Shards of
// 64 KiB or more are further rounded up to a multiple of 64 bytes (adding
// under 0.1%), which keeps every shard cache-line aligned and lets the
// fastest kernels be used.
func (e *Encoder) ShardSize(dataLen int) int {
	n := (dataLen + e.dataShards - 1) / e.dataShards
	if n >= alignShardsFrom {
		n = (n + 63) &^ 63
	}
	return n
}

// alignShardsFrom is the shard size from which ShardSize rounds up to a
// multiple of 64 bytes.
const alignShardsFrom = 64 << 10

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

// AppendJoin appends the first outSize bytes of the concatenated data shards
// to dst and returns the extended slice, like Join but into memory. It grows
// dst only if needed, so passing a dst with enough spare capacity avoids
// allocating, and it copies large shards using several goroutines (see
// WithMaxGoroutines). All data shards must be present.
func (e *Encoder) AppendJoin(dst []byte, shards [][]byte, outSize int) ([]byte, error) {
	if len(shards) < e.dataShards {
		return dst, ErrShardCount
	}
	shards = shards[:e.dataShards]
	total := 0
	for _, s := range shards {
		if len(s) == 0 {
			return dst, ErrTooFewShards
		}
		total += len(s)
	}
	if total < outSize {
		return dst, ErrShortData
	}

	dst = slices.Grow(dst, outSize)
	parallelGather(dst[len(dst):len(dst)+outSize], shards, e.maxGoroutines)
	return dst[:len(dst)+outSize], nil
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
	forRanges(len(inputs[0]), maxGoroutines, func(start, end int) {
		codeRange(rows, tables, inputs, outputs, start, end)
	})
}

// forRanges splits [0, size) into ranges of whole chunks, each at least
// minBytesPerWorker long, and calls fn on each: on up to maxGoroutines
// goroutines (0 means GOMAXPROCS), or directly when there is only one range.
func forRanges(size, maxGoroutines int, fn func(start, end int)) {
	if maxGoroutines <= 0 {
		maxGoroutines = runtime.GOMAXPROCS(0)
	}
	workers := min(maxGoroutines, size/minBytesPerWorker)
	if workers <= 1 {
		fn(0, size)
		return
	}
	per := (size + workers - 1) / workers
	per = (per + chunkSize - 1) / chunkSize * chunkSize
	var wg sync.WaitGroup
	for start := 0; start < size; start += per {
		end := min(start+per, size)
		wg.Go(func() { fn(start, end) })
	}
	wg.Wait()
}

// ntMinShardSize is the shard size from which outputs are written with
// non-temporal stores, when available. Below it, the outputs are likely to be
// read again soon (by the caller, or by Verify) and are better left in cache.
var ntMinShardSize = 1 << 20

// useNT reports whether to write outs with the non-temporal kernel at offset
// off: the kernel must exist, the shards must be large, and every output must
// be 32-byte aligned at off.
func useNT(outs [][]byte, off int) bool {
	if simdKernelsNT[len(outs)] == nil || len(outs[0]) < ntMinShardSize {
		return false
	}
	for _, o := range outs {
		if (uintptr(unsafe.Pointer(unsafe.SliceData(o)))+uintptr(off))%32 != 0 {
			return false
		}
	}
	return true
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
					kernel := simdKernels[len(outs)]
					if useNT(outs, cs) {
						kernel = simdKernelsNT[len(outs)]
					}
					kernel(t, inputs, outs, cs, n)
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

// minCopyPerWorker is the smallest piece of a copy worth giving its own
// goroutine.
const minCopyPerWorker = 256 << 10

// parallelCopy copies src into dst like copy, splitting large copies between
// up to maxGoroutines goroutines (0 means GOMAXPROCS).
func parallelCopy(dst, src []byte, maxGoroutines int) {
	n := min(len(dst), len(src))
	if maxGoroutines <= 0 {
		maxGoroutines = runtime.GOMAXPROCS(0)
	}
	workers := min(maxGoroutines, n/minCopyPerWorker)
	if workers <= 1 {
		copy(dst, src)
		return
	}
	per := (n + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < n; start += per {
		end := min(start+per, n)
		wg.Go(func() { copy(dst[start:end], src[start:end]) })
	}
	wg.Wait()
}

// parallelGather fills dst with the start of the concatenation of srcs,
// splitting the copy between up to maxGoroutines goroutines (0 means
// GOMAXPROCS). The srcs together must hold at least len(dst) bytes.
func parallelGather(dst []byte, srcs [][]byte, maxGoroutines int) {
	if maxGoroutines <= 0 {
		maxGoroutines = runtime.GOMAXPROCS(0)
	}
	workers := min(maxGoroutines, len(dst)/minCopyPerWorker)
	if workers <= 1 {
		gather(dst, srcs, 0)
		return
	}
	per := (len(dst) + workers - 1) / workers
	var wg sync.WaitGroup
	for start := 0; start < len(dst); start += per {
		end := min(start+per, len(dst))
		wg.Go(func() { gather(dst[start:end], srcs, start) })
	}
	wg.Wait()
}

// gather fills dst with bytes [off, off+len(dst)) of the concatenation of
// srcs.
func gather(dst []byte, srcs [][]byte, off int) {
	for _, s := range srcs {
		if len(dst) == 0 {
			return
		}
		if off >= len(s) {
			off -= len(s)
			continue
		}
		n := copy(dst, s[off:])
		dst = dst[n:]
		off = 0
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
