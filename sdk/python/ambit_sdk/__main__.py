import argparse
from .package import PackageError, validate_package


def main():
    parser = argparse.ArgumentParser(description="Ambit SDK package-contract tools")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate-package", help="Check manifest and artifact hashes, not model execution")
    check.add_argument("path")
    args = parser.parse_args()
    try:
        manifest = validate_package(args.path)
    except PackageError as error:
        parser.exit(2, f"{error}\n")
    print(f"Package contract OK: {manifest['name']} {manifest['package_version']}; backend compatibility not checked")


if __name__ == "__main__":
    main()
