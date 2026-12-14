import pandas as pd

from embedding_scripts.visualize_cluster_nb301 import cluster_tsne_csv


ARCHITECTURE = (
    "normal[skip_connect:0;sep_conv_3x3:1;avg_pool_3x3:0;dil_conv_3x3:1;"
    "sep_conv_5x5:1;max_pool_3x3:2;dil_conv_5x5:0;skip_connect:3]|"
    "reduce[avg_pool_3x3:0;sep_conv_5x5:1;max_pool_3x3:0;dil_conv_3x3:1;"
    "skip_connect:2;sep_conv_3x3:3;dil_conv_5x5:1;avg_pool_3x3:2]"
)


def test_clusters_saved_tsne_coordinates_and_exports_samples(tmp_path):
    rows = []
    for cluster_center, accuracy in [((0, 0), 91.0), ((30, 30), 94.0)]:
        for offset in [(-0.2, -0.1), (-0.1, 0.2), (0.1, -0.2), (0.2, 0.1)]:
            rows.append(
                {
                    "arch_string": ARCHITECTURE,
                    "val_accuracy": accuracy,
                    "tsne_x": cluster_center[0] + offset[0],
                    "tsne_y": cluster_center[1] + offset[1],
                }
            )
    source = tmp_path / "coordinates.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    output_prefix = tmp_path / "clustered"

    result = cluster_tsne_csv(
        source,
        output_prefix,
        min_cluster_size=4,
        min_samples=1,
        samples_per_cluster=1,
    )

    assert set(result["cluster"]) == {0, 1}
    samples = pd.read_csv(tmp_path / "clustered_cluster_samples.csv")
    assert set(samples["cluster"]) == {0, 1}
    assert (samples.groupby("cluster").size() == 2).all()
    assert (tmp_path / "clustered.png").is_file()
    assert (tmp_path / "clustered_cluster_summary.csv").is_file()
