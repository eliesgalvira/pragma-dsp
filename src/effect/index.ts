// v0.1: optional Effect wrappers.
// IMPORTANT: importing this requires the user to install `effect`.

import * as Effect from "effect/Effect";
import * as Stream from "effect/Stream";
import type { FftSides, WindowType } from "../xform/fourier.ts";
import { spectrumWith } from "../public/spectrum.ts";
import { Fourier } from "./Fourier.ts";

export { Fourier, FourierLive, type FourierService } from "./Fourier.ts";

export type SpectrumFxOptions = {
  sampleRate?: number;
  fftSize?: number;
  window?: WindowType;
  sides?: FftSides;
};

export type SpectrumFxResult = {
  frequencies: Float64Array;
  amplitude: Float64Array;
  phase: Float64Array;
  peak: {
    index: number;
    frequency: number;
    amplitude: number;
    phase: number;
  };
};

export const spectrumFx = (
  samples: ArrayLike<number>,
  options: SpectrumFxOptions = {}
) =>
  Effect.gen(function* () {
    const service = yield* Fourier;
    const { complex: _, ...rest } = spectrumWith(service, samples, options);
    const result: SpectrumFxResult = rest;
    return result;
  });

export const spectrumStream = (
  frames: Stream.Stream<Float32Array>,
  options: SpectrumFxOptions = {}
) =>
  Stream.mapEffect(frames, (frame) => spectrumFx(frame, options));
