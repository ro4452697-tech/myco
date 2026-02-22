from typing import Union
import numpy as np
import tensorflow as tf


def add_laplace_noise(
        values: Union[np.ndarray, tf.Tensor],
        epsilon: float,
        sensitivity: float = 1.0
) -> Union[np.ndarray, tf.Tensor]:
    """
    添加拉普拉斯噪声（基础差分隐私机制）

    Args:
        values: 待添加噪声的数值/张量
        epsilon: 隐私预算
        sensitivity: 函数敏感度

    Returns:
        添加噪声后的结果
    """
    if epsilon <= 0:
        raise ValueError("隐私预算epsilon必须大于0")

    scale = sensitivity / epsilon
    if isinstance(values, np.ndarray):
        noise = np.random.laplace(0, scale, size=values.shape)
        return values + noise
    elif isinstance(values, tf.Tensor):
        noise = tf.random.laplace(tf.shape(values), 0.0, scale, dtype=values.dtype)
        return values + noise
    else:
        raise TypeError("仅支持np.ndarray或tf.Tensor类型")


def add_gaussian_noise(
        values: Union[np.ndarray, tf.Tensor],
        epsilon: float,
        delta: float = 1e-5,
        sensitivity: float = 1.0
) -> Union[np.ndarray, tf.Tensor]:
    """
    添加高斯噪声（原论文PrivDPR核心：满足(ε,δ)-差分隐私）

    Args:
        values: 待添加噪声的数值/张量
        epsilon: 隐私预算
        delta: 松弛参数（原论文默认1e-5）
        sensitivity: 函数敏感度

    Returns:
        添加噪声后的结果
    """
    if epsilon <= 0 or delta <= 0:
        raise ValueError("epsilon和delta必须大于0")

    # 原论文中的高斯噪声标准差计算公式
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon

    if isinstance(values, np.ndarray):
        noise = np.random.normal(0, sigma, size=values.shape)
        return values + noise
    elif isinstance(values, tf.Tensor):
        noise = tf.random.normal(tf.shape(values), 0.0, sigma, dtype=values.dtype)
        return values + noise
    else:
        raise TypeError("仅支持np.ndarray或tf.Tensor类型")


def clip_values(
        values: Union[np.ndarray, tf.Tensor],
        clip_min: float,
        clip_max: float
) -> Union[np.ndarray, tf.Tensor]:
    """
    全局裁剪函数（PrivDPR类调用此函数，而非类方法）
    Args:
        values: 待裁剪的数组/张量
        clip_min: 最小值
        clip_max: 最大值
    Returns:
        裁剪后结果
    """
    if clip_min >= clip_max:
        raise ValueError("clip_min必须小于clip_max")

    if isinstance(values, np.ndarray):
        return np.clip(values, clip_min, clip_max)
    elif isinstance(values, tf.Tensor):
        return tf.clip_by_value(values, clip_min, clip_max)
    else:
        raise TypeError("仅支持np.ndarray或tf.Tensor")
