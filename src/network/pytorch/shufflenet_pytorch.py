from torchvision import models

from network.pytorch.base_profiler import profile_network, standard_arg_parser


def build_model():
    return models.shufflenet_v2_x1_0(weights=None)


def main():
    parser = standard_arg_parser("PyTorch ShuffleNet V2 profiling")
    args = parser.parse_args()
    profile_network(
        build_model_fn=build_model,
        input_shape=(3, args.input_size, args.input_size),
        batch_size=args.batch_size,
        num_runs=args.num_runs,
        warm_up=args.warm_up,
        device=args.device,
        range_prefix="shufflenet",
    )


if __name__ == "__main__":
    main()
