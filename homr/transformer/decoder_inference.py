from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort

from homr.onnx_providers import gpu_providers
from homr.simple_logging import eprint
from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote
from homr.type_definitions import NDArray

# the symbols a staff starts with; time signatures are kept, never forced
PREFIX_KINDS = (("clef", "clef"), ("key", "keySignature"), ("time", "timeSignature"))


@dataclass(frozen=True)
class StaffPrefix:
    """The clef and key signature a staff is known to start with, as decoder tokens
    ("clef_C1", "keySignature_2"); None where not known."""

    clef: str | None = None
    key: str | None = None


def _without_octave(clef: str) -> str:
    """clef_G2_8vb -> clef_G2"""
    return clef.removesuffix("_8vb").removesuffix("_8va")


# the samples of one decoder step: rhythm, pitch, lift, position, articulation, slur
Samples = tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]


class _Prefix:
    """Replaces or puts in the clef and key signature a staff starts with, see
    ScoreDecoder.generate."""

    def __init__(self, prefix: StaffPrefix, config: Config) -> None:
        self.config = config
        given = {"clef": prefix.clef, "key": prefix.key}
        self.want = {
            k: config.rhythm_vocab[v] for k, v in given.items() if v in config.rhythm_vocab
        }
        self.done: set[str] = set()
        self.active = True
        self.inv = {v: k for k, v in config.rhythm_vocab.items()}

    @staticmethod
    def kind(token: str) -> str | None:
        for kind, start in PREFIX_KINDS:
            if token.startswith(start):
                return kind
        return None

    def _agrees(self, kind: str, token: str) -> bool:
        """A plain clef which is wanted accepts the decoder's octave clef of the same sign
        (clef_G2 and clef_G2_8vb): the prefix gives the sign, not the octave."""
        wanted = self.inv[self.want[kind]]
        if token == wanted:
            return True
        return kind == "clef" and wanted == _without_octave(wanted) == _without_octave(token)

    def _tokens(self, kind: str) -> Samples:
        """The symbol as the training data writes it: a clef has a position and its
        other fields empty, a key signature has none of them."""
        cfg = self.config
        field = empty if kind == "clef" else nonote
        position = "upper" if kind == "clef" else nonote
        return (
            np.array([[self.want[kind]]]),
            np.array([[cfg.pitch_vocab[field]]]),
            np.array([[cfg.lift_vocab[field]]]),
            np.array([[cfg.position_vocab[position]]]),
            np.array([[cfg.articulation_vocab[field]]]),
            np.array([[cfg.slur_vocab[field]]]),
        )

    def choose(self, rhythm: int) -> Samples | None:
        """None to keep the decoder's choice, else the samples to take instead."""
        if not self.active:
            return None
        token = self.inv[rhythm]
        if token == "chord":  # joins the clefs of a grand staff: still the prefix
            return None
        kind = self.kind(token)
        if kind is not None:
            self.done.add(kind)
            if kind in self.want and not self._agrees(kind, token):
                return self._tokens(kind)
            return None
        # the first symbol after the prefix: put in what is missing, clef first
        if rhythm != self.config.eos_token:
            for missing in ("clef", "key"):
                if missing in self.want and missing not in self.done:
                    if missing == "key" and self.inv[self.want["key"]] == "keySignature_0":
                        continue
                    self.done.add(missing)
                    return self._tokens(missing)
        self.active = False
        return None


class ScoreDecoder:
    def __init__(
        self,
        transformer: ort.InferenceSession,
        fp16: bool,
        use_gpu: bool,
        config: Config,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.config = config
        self.net = transformer
        self.io_binding = self.net.io_binding()
        self.max_seq_len = config.max_seq_len
        self.eos_token = config.eos_token

        self.inv_rhythm_vocab = {v: k for k, v in config.rhythm_vocab.items()}
        self.inv_pitch_vocab = {v: k for k, v in config.pitch_vocab.items()}
        self.inv_lift_vocab = {v: k for k, v in config.lift_vocab.items()}
        self.inv_articulation_vocab = {v: k for k, v in config.articulation_vocab.items()}
        self.inv_slur_vocab = {v: k for k, v in config.slur_vocab.items()}
        self.inv_position_vocab = {v: k for k, v in config.position_vocab.items()}

        self.fp16 = fp16
        self.use_gpu = use_gpu
        self.device = "cuda" if use_gpu else "cpu"
        self.device_id = 0
        self.output_names = [
            "out_rhythms",
            "out_pitchs",
            "out_lifts",
            "out_positions",
            "out_articulations",
            "out_slurs",
            "attention",
        ]

    def generate(
        self,
        start_tokens: NDArray,
        nonote_tokens: NDArray,
        prefix: StaffPrefix | None = None,
        **kwargs: Any,
    ) -> list[EncodedSymbol]:
        """Greedy decoding of one staff.

        prefix: the clef and key signature the staff is known to start with. Until the
        first symbol which is not a clef, key or time signature, a clef or key signature
        the decoder chooses is replaced by the given one, and one it leaves out is put
        in; the notes are then decoded under them. The two clefs of a grand staff are
        joined by a chord token: give it no clef."""
        num_dims = len(start_tokens.shape)

        if num_dims == 1:
            start_tokens = start_tokens[None, :]

        b, t = start_tokens.shape

        out_rhythm = start_tokens
        out_pitch = nonote_tokens
        out_lift = nonote_tokens
        out_articulations = nonote_tokens
        out_slurs = nonote_tokens
        cache, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context = kwargs["context"]
        context_reduced = kwargs["context"][:, :1]

        symbols: list[EncodedSymbol] = []
        forcing = _Prefix(prefix, self.config) if prefix is not None else None

        for step in range(self.max_seq_len):
            x_lift = out_lift[:, -1:]  # for all: shape=(1,1)
            x_pitch = out_pitch[:, -1:]
            x_rhythm = out_rhythm[:, -1:]
            x_articulations = out_articulations[:, -1:]
            x_slurs = out_slurs[:, -1:]

            # after the first step we don't pass the full context into the decoder
            # x_transformers uses [:, :0] to split the context
            # which caused a Reshape error when loading the onnx model
            context = context if step == 0 else context_reduced

            # Bind Inputs
            self.io_binding.bind_cpu_input("rhythms", x_rhythm)
            self.io_binding.bind_cpu_input("pitchs", x_pitch)
            self.io_binding.bind_cpu_input("lifts", x_lift)
            self.io_binding.bind_cpu_input("articulations", x_articulations)
            self.io_binding.bind_cpu_input("slurs", x_slurs)
            self.io_binding.bind_cpu_input("context", context)
            self.io_binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
            for name, cache_val in zip(kv_input_names, cache, strict=True):
                self.io_binding.bind_ortvalue_input(name, cache_val)

            # Bind Outputs
            for name in output_names:
                self.io_binding.bind_output(name, self.device, self.device_id)

            # Run inference
            self.net.run_with_iobinding(iobinding=self.io_binding)

            # Get outputs
            outputs = self.io_binding.get_outputs()
            cache = outputs[7:]

            # Greedy decoding: pick the highest logit directly for each output
            rhythmsp = outputs[0].numpy()
            pitchsp = outputs[1].numpy()
            liftsp = outputs[2].numpy()
            positionsp = outputs[3].numpy()
            articulationsp = outputs[4].numpy()
            slursp = outputs[5].numpy()
            attention = outputs[6].numpy()

            rhythm_sample = np.array([[rhythmsp[:, -1, :].argmax()]])
            pitch_sample = np.array([[pitchsp[:, -1, :].argmax()]])
            lift_sample = np.array([[liftsp[:, -1, :].argmax()]])
            articulation_sample = np.array([[articulationsp[:, -1, :].argmax()]])
            slur_sample = np.array([[slursp[:, -1, :].argmax()]])
            position_sample = np.array([[positionsp[:, -1, :].argmax()]])

            if forcing is not None:
                forced = forcing.choose(int(rhythm_sample[0][0]))
                if forced is not None:
                    (
                        rhythm_sample,
                        pitch_sample,
                        lift_sample,
                        position_sample,
                        articulation_sample,
                        slur_sample,
                    ) = forced

            lift_token = detokenize(lift_sample, self.inv_lift_vocab)
            pitch_token = detokenize(pitch_sample, self.inv_pitch_vocab)
            rhythm_token = detokenize(rhythm_sample, self.inv_rhythm_vocab)
            articulation_token = detokenize(articulation_sample, self.inv_articulation_vocab)
            slur_token = detokenize(slur_sample, self.inv_slur_vocab)
            position_token = detokenize(position_sample, self.inv_position_vocab)

            if rhythm_sample[0][0] == self.eos_token:
                break

            symbol = EncodedSymbol(
                rhythm=rhythm_token[0],
                pitch=pitch_token[0],
                lift=lift_token[0],
                articulation=articulation_token[0],
                slur=slur_token[0],
                position=position_token[0],
                coordinates=attention,
            )
            symbols.append(symbol)

            out_lift = np.concatenate((out_lift, lift_sample), axis=-1)
            out_pitch = np.concatenate((out_pitch, pitch_sample), axis=-1)
            out_rhythm = np.concatenate((out_rhythm, rhythm_sample), axis=-1)
            out_articulations = np.concatenate((out_articulations, articulation_sample), axis=-1)
            out_slurs = np.concatenate((out_slurs, slur_sample), axis=-1)

        return symbols

    def init_cache(self, cache_len: int = 0) -> tuple[list[NDArray], list[str], list[str]]:
        cache = []
        input_names = []
        output_names = []
        heads = self.config.decoder_heads
        head_dim = self.config.decoder_dim // heads
        for i in range(self.config.decoder_depth * 4):
            if self.fp16:  # the cache needs to be fp16 as well
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float16),
                        self.device,
                        self.device_id,
                    )
                )
            else:
                cache.append(
                    ort.OrtValue.ortvalue_from_numpy(
                        np.zeros((1, heads, cache_len, head_dim), dtype=np.float32),
                        self.device,
                        self.device_id,
                    )
                )
            input_names.append(f"cache_in{i}")
            output_names.append(f"cache_out{i}")
        return cache, input_names, output_names


def detokenize(tokens: NDArray, vocab: dict[int, str]) -> list[str]:
    toks = [vocab[tok.item()] for tok in tokens]
    toks = [t for t in toks if t not in ("[BOS]", "[EOS]", "[PAD]")]
    return toks


def get_decoder(config: Config) -> ScoreDecoder:
    """
    Returns Tromr's Decoder
    """
    use_gpu = False
    if config.use_gpu_inference:
        try:
            providers, device = gpu_providers()
            onnx_transformer = ort.InferenceSession(
                config.filepaths.decoder_path_fp16, providers=providers
            )
            fp16 = True
            # Sometimes Ort falls automatically back to the CPU EP
            # if so we get an error due to the device selection in init_cache().
            # CoreML binds IO on the CPU (device == "cpu") even when the GPU/ANE runs the
            # compute, so we only flip use_gpu on when CUDA/ROCm device memory is in play.
            active = onnx_transformer.get_providers()
            if device == "cuda":
                for active_provider in active:
                    if active_provider in {"CUDAExecutionProvider", "ROCMExecutionProvider"}:
                        use_gpu = True
                        break
                if not use_gpu:
                    eprint(
                        "Onnxruntime is not using GPU and therefore falling back to CPU. "
                        "This is slow."
                    )

        except Exception as ex:
            eprint(ex)
            eprint("Going on without GPU support")
            onnx_transformer = ort.InferenceSession(config.filepaths.decoder_path_fp16)
            fp16 = True

    else:
        onnx_transformer = ort.InferenceSession(config.filepaths.decoder_path)
        fp16 = False

    return ScoreDecoder(onnx_transformer, fp16, use_gpu, config=config)
