"""Open the interactive scene playground."""

from endless_voices.cli.view_samples import main as view_samples


def main(argv=None):
    return view_samples(argv, play=True)
