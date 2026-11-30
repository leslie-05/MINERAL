"""One entry point for the MINERAL handover."""
import argparse
from importlib import import_module
import sys

COMMANDS = {
    "setup": ("setup", "compile both engines"),
    "demo": ("demo", "compare both methods on one real-image example"),
    "view": ("dashboard", "open the local navigation console"),
    "benchmark": ("benchmark", "run the paired experiment"),
    "report": ("report", "regenerate the study figures"),
    "data": ("data", "download, rebuild, or validate assets"),
    "simulate": ("simulate", "render the ten Kaguya-derived trajectories"),
}


def main():
    description = "\n".join(f"  {command:12} {hint}" for command,(_,hint) in COMMANDS.items())
    parser = argparse.ArgumentParser(prog="mineral", description="MINERAL lunar optical navigation",
                                     epilog=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    arguments = sys.argv[1:]
    if not arguments:
        parser.print_help()
        return
    command = parser.parse_args(arguments[:1]).command
    import_module(f"mineral.{COMMANDS[command][0]}").main(arguments[1:])


if __name__ == "__main__":
    main()
