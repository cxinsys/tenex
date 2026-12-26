"""Build the Apple Silicon wheel for preordered TE inputs."""
if __package__:
    from .build_apple_wheel import main
else:
    from build_apple_wheel import main

if __name__ == "__main__":
    main(te_only=True)
