"""Start the local document assistant."""

import argparse

from doc_helper.web import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app()
    loopback_hosts = ["localhost", "127.0.0.1", "[::1]"]
    if args.host in {"localhost", "127.0.0.1", "::1"}:
        app.config["TRUSTED_HOSTS"] = loopback_hosts
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
