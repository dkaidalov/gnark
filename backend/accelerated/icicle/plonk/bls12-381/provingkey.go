//go:build icicle

package bls12381

import (
	"io"
	"sync"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	icicle_core "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/core"
)

type deviceInfo struct {
	CosetGenerator [fr.Limbs * 2]uint32

	// Pinned (persistent) vectors - only populated if PinToGPU is true
	PinnedKzgLagrangeG1 icicle_core.DeviceSlice // KZG Lagrange SRS G1 points
	PinnedKzgG1         icicle_core.DeviceSlice // KZG canonical SRS G1 points
}

// ProvingKey wraps the standard PLONK proving key with ICICLE device pointers.
type ProvingKey struct {
	plonk_bls12381.ProvingKey
	*deviceInfo
	setupMu  sync.Mutex // Protects concurrent deviceInfo initialization
	PinToGPU bool       // If true, pre-load and keep all vectors in GPU memory (default: false)
}

// FreeGPUResources releases all GPU memory associated with this proving key.
func (pk *ProvingKey) FreeGPUResources() {
	if pk.deviceInfo == nil {
		return
	}
	if pk.PinnedKzgLagrangeG1.IsOnDevice() {
		pk.PinnedKzgLagrangeG1.Free()
	}
	if pk.PinnedKzgG1.IsOnDevice() {
		pk.PinnedKzgG1.Free()
	}
	pk.deviceInfo = nil
}

// WriteTo serializes the proving key to the writer.
// It delegates to the embedded plonk proving key.
func (pk *ProvingKey) WriteTo(w io.Writer) (n int64, err error) {
	return pk.ProvingKey.WriteTo(w)
}

// ReadFrom deserializes the proving key from the reader.
// It delegates to the embedded plonk proving key and resets device pointers.
func (pk *ProvingKey) ReadFrom(r io.Reader) (n int64, err error) {
	pk.deviceInfo = nil // Force re-initialization on next Prove
	return pk.ProvingKey.ReadFrom(r)
}

// UnsafeReadFrom deserializes the proving key from the reader without subgroup checks.
func (pk *ProvingKey) UnsafeReadFrom(r io.Reader) (n int64, err error) {
	pk.deviceInfo = nil // Force re-initialization on next Prove
	return pk.ProvingKey.UnsafeReadFrom(r)
}
