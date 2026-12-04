"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

CLASS_NAMES = ["setosa", "versicolor", "virginica"]
CLASS_COLORS = ["#4daf4a","#377eb8", "#e41a1c"]
FEATURE_NAMES_3D = [
    "Sepal width (cm)",
    "Petal length (cm)",
    "Petal width (cm)",
]

# Task 1A：二维分类区域
def plot_regions(ax, xx, yy, region, X, y):
    background_cmap = ListedColormap(
        ["#ccebc5", "#b3cde3", "#fbb4ae"]
    )

    # 绘制模型预测区域
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=background_cmap,
        alpha=0.65,
    )

    # 绘制真实花朵
    for class_id, (name, color) in enumerate(
        zip(CLASS_NAMES, CLASS_COLORS)
    ):
        mask = y == class_id

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            c=color,
            edgecolors="black",
            linewidths=0.5,
            s=35,
            label=name,
        )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted class regions")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(title="Observed species")


# Task 1B：每个类别的概率图
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # 所有图片使用完全相同的概率范围
    levels = np.linspace(0.0, 1.0, 11)

    for class_id, ax in enumerate(axes):
        probability = probabilities[:, :, class_id]

        contour = ax.contourf(
            xx,
            yy,
            probability,
            levels=levels,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )

        colorbar = ax.figure.colorbar(
            contour,
            ax=ax,
            ticks=np.linspace(0.0, 1.0, 6),
        )
        colorbar.set_label("Predicted probability")

        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_title(f"P({class_names[class_id]})")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())


def _decision_plane(model, X, resolution=40):
    """计算逻辑回归概率为0.5的决策平面。"""
    weights = model.coef_[0]
    bias = model.intercept_[0]

    x0 = np.linspace(X[:, 0].min(), X[:, 0].max(), resolution)
    x1 = np.linspace(X[:, 1].min(), X[:, 1].max(), resolution)
    plane_x0, plane_x1 = np.meshgrid(x0, x1)

    # w0*x0 + w1*x1 + w2*x2 + b = 0
    plane_x2 = -(
        weights[0] * plane_x0
        + weights[1] * plane_x1
        + bias
    ) / weights[2]

    return plane_x0, plane_x1, plane_x2


def _draw_observations_3d(ax, X, y):
    """绘制 versicolor 和 virginica 的真实样本。"""
    binary_names = {
        1: "versicolor",
        2: "virginica",
    }

    binary_colors = {
        1: "#377eb8",
        2: "#e41a1c",
    }

    binary_markers = {
        1: "o",
        2: "^",
    }

    for class_id in model_classes(y):
        mask = y == class_id

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            c=binary_colors[class_id],
            marker=binary_markers[class_id],
            s=45,
            edgecolors="black",
            linewidths=0.5,
            label=binary_names[class_id],
        )


def model_classes(y):
    """返回数据中实际存在的类别。"""
    return np.unique(y)


def _label_3d_axes(ax):
    ax.set_xlabel(FEATURE_NAMES_3D[0])
    ax.set_ylabel(FEATURE_NAMES_3D[1])
    ax.set_zlabel(FEATURE_NAMES_3D[2])


# Task 2：三维决策边界
def plot_boundary_3d(ax, model, X, y):
    _draw_observations_3d(ax, X, y)

    plane_x0, plane_x1, plane_x2 = _decision_plane(model, X)

    # 限制平面的显示范围，避免超出数据空间过多
    plane_x2 = np.ma.masked_outside(
        plane_x2,
        X[:, 2].min(),
        X[:, 2].max(),
    )

    ax.plot_surface(
        plane_x0,
        plane_x1,
        plane_x2,
        color="gray",
        alpha=0.35,
        edgecolor="none",
    )

    _label_3d_axes(ax)
    ax.set_title("Decision boundary: P(virginica) = 0.5")
    ax.legend(title="Observed species")



def _make_probe_grid(X, points_per_axis=12):
    """在三个特征的取值范围内建立三维探测网格。"""
    axes = [
        np.linspace(X[:, i].min(), X[:, i].max(), points_per_axis)
        for i in range(3)
    ]

    grid_x0, grid_x1, grid_x2 = np.meshgrid(
        *axes,
        indexing="ij",
    )

    probes = np.column_stack(
        [
            grid_x0.ravel(),
            grid_x1.ravel(),
            grid_x2.ravel(),
        ]
    )

    return probes


# Task 3：三维概率图
def plot_probability_3d(ax, model, X, y):
    probes = _make_probe_grid(X)

    # classes_ 是 [1, 2]，先找到 virginica 对应的概率列
    virginica_column = np.flatnonzero(model.classes_ == 2)[0]
    probability = model.predict_proba(probes)[:, virginica_column]

    probability_points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probability,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=12,
        alpha=0.25,
    )

    # 在概率探测点上叠加真实样本
    _draw_observations_3d(ax, X, y)

    colorbar = ax.figure.colorbar(
        probability_points,
        ax=ax,
        shrink=0.72,
        pad=0.10,
        ticks=np.linspace(0.0, 1.0, 6),
    )
    colorbar.set_label("P(virginica)")

    _label_3d_axes(ax)
    ax.set_title("Virginica probability in feature space")
    ax.legend(title="Observed species")


# Task 4：扩展——将概率图和决策平面组合
def plot_combined_3d(ax, model, X, y):
    probes = _make_probe_grid(X)

    virginica_column = np.flatnonzero(model.classes_ == 2)[0]
    probability = model.predict_proba(probes)[:, virginica_column]

    probability_points = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probability,
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        s=13,
        alpha=0.22,
    )

    # 叠加 P(virginica)=0.5 的决策平面
    plane_x0, plane_x1, plane_x2 = _decision_plane(model, X)

    plane_x2 = np.ma.masked_outside(
        plane_x2,
        X[:, 2].min(),
        X[:, 2].max(),
    )

    ax.plot_surface(
        plane_x0,
        plane_x1,
        plane_x2,
        color="yellow",
        alpha=0.32,
        edgecolor="black",
        linewidth=0.15,
    )

    _draw_observations_3d(ax, X, y)

    colorbar = ax.figure.colorbar(
        probability_points,
        ax=ax,
        shrink=0.72,
        pad=0.10,
        ticks=np.linspace(0.0, 1.0, 6),
    )
    colorbar.set_label("P(virginica)")

    _label_3d_axes(ax)
    ax.set_title("Extension: probability field and decision plane")
    ax.legend(title="Observed species")


# 本方案的 Task 4 使用 plot_combined_3d，因此不需要动画接口
def draw_frame(ax, state, grid, shape, X, y):
    """Optional animation hook; unused by the combined-view extension."""
    pass
