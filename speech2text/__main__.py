import argparse
import subprocess
from pathlib import Path

from .config import CONFIG
from .transcribe import transcribe


def main():
    parser = argparse.ArgumentParser(description='Soundtrack separation, FireRedVAD and Parakeet v3.')
    parser.add_argument('input', type=Path, help='Audio or video file')
    parser.add_argument('-o', '--output', type=Path, default=CONFIG['output']['directory'],
                        help='Parent directory for runs (default: %(default)s)')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default=CONFIG['device'],
                        help='HTDemucs and Parakeet device (default: %(default)s)')
    args = parser.parse_args()
    try:
        print(transcribe(args.input, args.output, device=args.device))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
