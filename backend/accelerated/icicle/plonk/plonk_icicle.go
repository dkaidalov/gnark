//go:build icicle

package plonk

import (
	"fmt"
	"sync"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark/backend/plonk"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	cs_bls12381 "github.com/consensys/gnark/constraint/bls12-381"
	"github.com/consensys/gnark/logger"

	icicle_plonk_bls12381 "github.com/consensys/gnark/backend/accelerated/icicle/plonk/bls12-381"

	icicle_runtime "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/runtime"

	"github.com/consensys/gnark/backend/accelerated/icicle"
)

var onceWarmUpDevice sync.Once

// warmUpDevice performs one-time initialization of the ICICLE backend and warms up all available devices.
func warmUpDevice(config *icicle.Config) {
	onceWarmUpDevice.Do(func() {
		log := logger.Logger()
		if config.BackendLibs != "" {
			err := icicle_runtime.LoadBackend(config.BackendLibs, true)
			if err != icicle_runtime.Success {
				panic(fmt.Sprintf("custom ICICLE backend loading error: %s", err.AsString()))
			}
		} else {
			err := icicle_runtime.LoadBackendFromEnvOrDefault()
			if err != icicle_runtime.Success {
				panic(fmt.Sprintf("default ICICLE backend loading error: %s", err.AsString()))
			}
		}
		nbDev, err := icicle_runtime.GetDeviceCount()
		if err != icicle_runtime.Success {
			panic(fmt.Sprintf("ICICLE get device count error: %s", err.AsString()))
		}
		log.Debug().Int("nbDev", nbDev).Msg("ICICLE devices detected")
		for id := 0; id < nbDev; id++ {
			device := icicle_runtime.CreateDevice(config.Backend.String(), id)
			log.Debug().Int32("id", device.Id).Str("type", device.GetDeviceType()).Msg("ICICLE device created")
			icicle_runtime.RunOnDevice(&device, func(args ...any) {
				stream, err := icicle_runtime.CreateStream()
				if err != icicle_runtime.Success {
					panic(fmt.Sprintf("ICICLE create stream error: %s", err.AsString()))
				}
				err = icicle_runtime.WarmUpDevice(stream)
				if err != icicle_runtime.Success {
					panic(fmt.Sprintf("ICICLE device warmup error: %s", err.AsString()))
				}
			})
		}
	})
}

// Prove generates the proof of knowledge of a SparseR1CS with full witness (secret + public part).
//
// NB! the provided proving key must contain the device pointers required for
// the acceleration. Initialize and deserialize the proving key using
// [NewProvingKey] and the serialization methods.
func Prove(ccs constraint.ConstraintSystem, pk plonk.ProvingKey, fullWitness witness.Witness, opts ...icicle.Option) (plonk.Proof, error) {
	config, err := icicle.NewConfig(opts...)
	if err != nil {
		return nil, fmt.Errorf("initializing config: %w", err)
	}
	warmUpDevice(config)
	switch _ccs := ccs.(type) {
	case *cs_bls12381.SparseR1CS:
		return icicle_plonk_bls12381.Prove(_ccs, pk.(*icicle_plonk_bls12381.ProvingKey), fullWitness, config)
	default:
		panic("icicle PLONK backend only supports BLS12-381 curve")
	}
}

// Setup generates a proving and verifying key for a given SparseR1CS.
//
// The method wraps the [plonk.Setup] method, but the returned proving key
// contains device pointers for acceleration.
func Setup(ccs constraint.ConstraintSystem, srs, srsLagrange kzg.SRS) (plonk.ProvingKey, plonk.VerifyingKey, error) {
	switch ccs.(type) {
	case *cs_bls12381.SparseR1CS:
		cpuPk, vk, err := plonk.Setup(ccs, srs, srsLagrange)
		if err != nil {
			return nil, nil, err
		}
		// Wrap the CPU proving key in an ICICLE proving key
		iciclePk := &icicle_plonk_bls12381.ProvingKey{}
		iciclePk.ProvingKey = *cpuPk.(*plonk_bls12381.ProvingKey)
		return iciclePk, vk, nil
	default:
		panic("icicle PLONK backend only supports BLS12-381 curve")
	}
}

// NewProvingKey creates a new empty proving key for deserializing into.
//
// The method is compatible with [plonk.NewProvingKey], but returns an
// ICICLE proving key with device pointers for acceleration.
func NewProvingKey(curveID ecc.ID) plonk.ProvingKey {
	switch curveID {
	case ecc.BLS12_381:
		return &icicle_plonk_bls12381.ProvingKey{}
	default:
		panic("icicle PLONK backend only supports BLS12-381 curve")
	}
}
