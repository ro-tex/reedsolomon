package reedsolomon_test

import (
	"fmt"
	"os"

	"github.com/ro-tex/reedsolomon"
)

func Example() {
	data := []byte("Hello, erasure coding!")

	enc, err := reedsolomon.New(4, 2)
	if err != nil {
		panic(err)
	}
	shards, _ := enc.Split(data)
	if err := enc.Encode(shards); err != nil {
		panic(err)
	}

	// Lose any two shards.
	shards[1] = nil
	shards[4] = nil

	if err := enc.Reconstruct(shards); err != nil {
		panic(err)
	}
	if err := enc.Join(os.Stdout, shards, len(data)); err != nil {
		panic(err)
	}
	fmt.Println()
	// Output: Hello, erasure coding!
}
