//go:build !icicle

package plonk

import (
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark/backend/accelerated/icicle"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
)

// Prove generates the proof of knowledge of a SparseR1CS with full witness (secret + public part).
func Prove(ccs constraint.ConstraintSystem, pk plonk.ProvingKey, fullWitness witness.Witness, opts ...icicle.Option) (plonk.Proof, error) {
	panic("icicle backend requested but program compiled without 'icicle' build tag")
}

// Setup generates a proving and verifying key for a given SparseR1CS.
func Setup(ccs constraint.ConstraintSystem, srs, srsLagrange kzg.SRS) (plonk.ProvingKey, plonk.VerifyingKey, error) {
	panic("icicle backend requested but program compiled without 'icicle' build tag")
}

// NewProvingKey creates a new empty proving key for deserializing into.
func NewProvingKey(curveID ecc.ID) plonk.ProvingKey {
	panic("icicle backend requested but program compiled without 'icicle' build tag")
}
