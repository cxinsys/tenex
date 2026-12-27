"""Generate the parameter-free Core ML count model with coremltools 9."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New Counts.mlpackage directory")
    args = parser.parse_args()
    if args.output.suffix != ".mlpackage" or args.output.exists():
        parser.error("choose a new path ending in .mlpackage")

    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    specs = [mb.TensorSpec(shape=(1, 1024, 512), dtype=types.fp16) for _ in range(2)]

    @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
    def count(x, y):
        return mb.matmul(x=x, y=y, transpose_y=True, name="counts")

    model = ct.convert(count, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       skip_model_load=True)
    model.save(str(args.output))
    # Git does not track the required empty weights directory.
    (args.output / "Data/com.apple.CoreML/weights/empty").touch()


if __name__ == "__main__":
    main()
