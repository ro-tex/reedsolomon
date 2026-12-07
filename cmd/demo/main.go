// Command demo demonstrates the reedsolomon library: it splits a
// message into data shards, adds parity, throws some shards away, and gets the
// message back.
//
// Usage:
//
//	go run ./cmd/demo [-data 4] [-parity 2] [message]
package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"strings"

	"github.com/ro-tex/reedsolomon"
)

func main() {
	dataShards := flag.Int("data", 4, "number of data shards")
	parityShards := flag.Int("parity", 2, "number of parity shards")
	flag.Parse()

	message := "Reed-Solomon codes let you lose shards and still recover every byte."
	if flag.NArg() > 0 {
		message = strings.Join(flag.Args(), " ")
	}
	data := []byte(message)

	// 1. Create an encoder.
	enc, err := reedsolomon.New(*dataShards, *parityShards)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Encoder: %d data + %d parity shards (survives losing any %d)\n\n",
		enc.DataShards(), enc.ParityShards(), enc.ParityShards())
	fmt.Printf("Original (%d bytes): %q\n\n", len(data), data)

	// 2. Split the data into equally sized shards, then compute parity.
	shards, err := enc.Split(data)
	if err != nil {
		log.Fatal(err)
	}
	if err := enc.Encode(shards); err != nil {
		log.Fatal(err)
	}
	fmt.Println("Shards after encoding:")
	printShards(enc, shards)

	ok, err := enc.Verify(shards)
	fmt.Printf("\nVerify: %v (err=%v)\n\n", ok, err)

	// 3. Lose as many shards as the parity allows, chosen at random.
	lost := rand.Perm(enc.TotalShards())[:enc.ParityShards()]
	for _, i := range lost {
		shards[i] = nil
	}
	fmt.Printf("Lost shards %v:\n", lost)
	printShards(enc, shards)

	// 4. Reconstruct the missing shards.
	if err := enc.Reconstruct(shards); err != nil {
		log.Fatal(err)
	}
	fmt.Println("\nAfter Reconstruct:")
	printShards(enc, shards)

	// 5. Join the data shards back into the original message.
	var out bytes.Buffer
	if err := enc.Join(&out, shards, len(data)); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nRecovered: %q\n", out.Bytes())
	fmt.Printf("Matches original: %v\n\n", bytes.Equal(out.Bytes(), data))

	// 6. Corruption is detected by Verify (but not located; that needs
	//    per-shard checksums).
	shards[0][0] ^= 0xff
	ok, _ = enc.Verify(shards)
	fmt.Printf("Flipped bits in shard 0 -> Verify: %v\n", ok)
	shards[0][0] ^= 0xff

	// 7. Losing more shards than there is parity is unrecoverable.
	for i := 0; i <= enc.ParityShards() && i < enc.TotalShards(); i++ {
		shards[i] = nil
	}
	err = enc.Reconstruct(shards)
	fmt.Printf("Lost %d shards -> Reconstruct: %v (ErrTooFewShards: %v)\n",
		enc.ParityShards()+1, err, errors.Is(err, reedsolomon.ErrTooFewShards))
}

func printShards(enc *reedsolomon.Encoder, shards [][]byte) {
	for i, s := range shards {
		kind := "data  "
		if i >= enc.DataShards() {
			kind = "parity"
		}
		if s == nil {
			fmt.Printf("  [%2d] %s  <missing>\n", i, kind)
			continue
		}
		fmt.Printf("  [%2d] %s  % x\n", i, kind, s)
	}
}
