"""Serve a published VLX-Decide model over HTTP."""

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path

from vlx_decide.http import MAX_BODY, check_request, handler_type
from vlx_decide_runtime import VLXDecide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--verify", choices=("size", "full"), default="full")
    parser.add_argument("--name", default="VLX-Decide-1.0-27B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    decider = VLXDecide.from_pretrained(
        args.model, revision=args.revision, device=args.device, batch_size=args.batch_size, verify=args.verify
    )
    ready = {"arch": decider.model.arch, "pointer_pool": decider.model.pointer_pool}
    handler = handler_type(decider, check_request, MAX_BODY, args.name, ready)
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Listening on http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
