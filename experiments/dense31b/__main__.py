import argparse
import json

from .gguf import PINNED_REVISION, convert, inspect, materialize


def main():
    parser = argparse.ArgumentParser(description='Gemma 4 dense text GGUF')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('convert')
    create.add_argument('source')
    create.add_argument('destination')
    create.add_argument('--revision', default=PINNED_REVISION)
    check = commands.add_parser('inspect')
    check.add_argument('model')
    check.add_argument('--verify', action='store_true')
    export = commands.add_parser('materialize')
    export.add_argument('base')
    export.add_argument('delta')
    export.add_argument('destination')
    export.add_argument('--quality', required=True)
    parity = commands.add_parser('verify-pending')
    for name in ('base', 'delta', 'pending', 'fixture', 'receipt'):
        parity.add_argument(name)
    parity.add_argument('--device', default='cuda')
    parity.add_argument('--quality', required=True)
    publish = commands.add_parser('publish')
    for name in ('base', 'delta', 'pending', 'quality', 'parity', 'destination'):
        publish.add_argument(name)
    quantize = commands.add_parser('quantize')
    quantize.add_argument('base')
    quantize.add_argument('calibration')
    quantize.add_argument('delta')
    quantize.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    quantize.add_argument('--resident-layers', type=int, default=0)
    quantize.add_argument('--max-tokens', type=int, default=2048)
    quantize.add_argument('--group', type=int, choices=(64, 128), default=128)
    quantize.add_argument('--tile-width', type=int, default=512)
    quantize.add_argument('--row-chunk', type=int, default=256)
    quantize.add_argument('--damp', type=float, default=.01)
    quantize.add_argument('--seed', type=int, default=42)
    smoke = commands.add_parser('smoke')
    smoke.add_argument('source')
    smoke.add_argument('base')
    smoke.add_argument('--tokens', type=int, nargs='+', default=[2, 3, 4, 5])
    smoke.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    smoke.add_argument('--resident-layers', type=int, default=0)
    smoke.add_argument('--stream-cpu', action='store_true')
    smoke.add_argument('--decode-steps', type=int, default=8)
    args = parser.parse_args()
    if args.command == 'convert':
        result = convert(args.source, args.destination, revision=args.revision)
    elif args.command == 'materialize':
        result = materialize(args.base, args.delta, args.destination, args.quality)
    elif args.command == 'inspect':
        result = inspect(args.model, args.verify)
    elif args.command == 'verify-pending':
        from .parity import verify_pending
        print(json.dumps(verify_pending(args.base, args.delta, args.pending, args.fixture, args.receipt, quality=args.quality, device=args.device), indent=2))
        return
    elif args.command == 'quantize':
        from pathlib import Path
        from .calibration import calibrate_mlp, load_calibration
        from .delta import DeltaStore
        from .runtime import DenseModel

        runtime = DenseModel(args.base, device=args.device, resident_layers=args.resident_layers)
        try:
            data = load_calibration(args.calibration, runtime.tokenizer, max_tokens=args.max_tokens, batch_size=1)
            settings = {'group': args.group, 'tile_width': args.tile_width, 'row_chunk': args.row_chunk,
                        'damp': args.damp, 'seed': args.seed, 'tokenized_sha256': data['tokenized_sha256']}
            if (Path(args.delta) / 'manifest.json').exists():
                store = DeltaStore.open(args.delta, args.base, data['source_sha256'], settings)
            else:
                store = DeltaStore.create(args.delta, args.base, data['source_sha256'], settings)
            calibrate_mlp(runtime, data['batches'], store, device=args.device,
                          progress=lambda row: print(json.dumps(row), flush=True))
            print(json.dumps({'completed_layers': store.completed_layers, 'base_model_sha256': store.manifest['base_model_sha256']}))
        finally:
            runtime.close()
        return
    elif args.command == 'smoke':
        from .runtime import smoke
        result = smoke(args.source, args.base, args.tokens, device=args.device, decode_steps=args.decode_steps,
                       resident_layers=args.resident_layers, stream_cpu=args.stream_cpu)
        print(json.dumps(result, indent=2))
        if not result['logits_exact'] or not result['tokens_exact']:
            raise SystemExit('source and GGUF inference differ')
        return
    else:
        from .parity import publish_pending
        print(json.dumps(publish_pending(args.base, args.delta, args.pending, args.quality, args.parity, args.destination), indent=2))
        return
    print(json.dumps({'sha256': result['sha256'], 'tensor_count': len(result['tensors'])}, indent=2))


if __name__ == '__main__':
    main()
