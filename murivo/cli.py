"""Command line: murivo synthesize | prepare | train"""
import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(prog="murivo", description="Murivo-TTS")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synthesize", help="turn text into a 48 kHz wav file")
    s.add_argument("--model", default="deca", help="release name or path to a .pt checkpoint")
    s.add_argument("--text", required=True)
    s.add_argument("--lang")
    s.add_argument("--speaker", help="voice slot number or voice name")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--steps", type=int)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--device")
    s.add_argument("--out", default="output.wav")

    for name, helptext in (("prepare", "download, filter and align training data"), ("train", "train from a config")):
        t = sub.add_parser(name, help=helptext)
        t.add_argument("--config", required=True)
        t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
        t.add_argument("--smoke", action="store_true", help="a few clips and steps, to check the setup")

    args = parser.parse_args(argv)
    if args.command == "synthesize":
        from .inference import MurivoTTS
        tts = MurivoTTS(args.model, device=args.device)
        audio = tts.synthesize(args.text, language=args.lang, speaker=args.speaker, speed=args.speed,
                               steps=args.steps, seed=args.seed)
        tts.save(args.out, audio)
        print(f"saved {args.out} ({len(audio) / 48000:.2f}s)")
        return

    from .config import load_config
    config = load_config(args.config, args.set, smoke=args.smoke)
    if args.command == "prepare":
        from .data import prepare_data
        prepare_data(config)
    else:
        from .train import make_samples, train
        train(config)
        make_samples(config)


if __name__ == "__main__":
    main()
