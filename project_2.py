import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.text as text
import matplotlib.axes as axes
import matplotlib as mpl

from dataclasses import dataclass, field
from typing import Callable

mpl.use("tkagg")


@dataclass
class Planar3R:
    """Struct for Planar 3R open chain link lengths"""

    L1: float = 1
    L2: float = 1
    L3: float = 1


@dataclass
class SolverConfig:
    """Struct for numerical IK methods"""

    solver: Callable
    meta: field(default_factory=dict) = None
    name: str = ""


def ForwardKinematics(
    planar3r: Planar3R,
    theta: np.ndarray,
) -> np.ndarray:
    """Analytical forward kinematics for a 3R planar open chain robot

    Args:
        planar3r (Planar3R): Robot object (specifies link lengths)
        theta (np.ndarray): (d, 3) shaped np.ndarray of joint angles (in radians). d is the number of timesteps to compute over

    Returns:
        np.ndarray: (d, 3) shaped np.ndarray of the end effector's frame in the base frame (x, y, phi)
    """

    j1, j2, j3 = theta[:, 0], theta[:, 1], theta[:, 2]

    x = (
        planar3r.L1 * np.cos(j1)
        + planar3r.L2 * np.cos(j1 + j2)
        + planar3r.L3 * np.cos(j1 + j2 + j3)
    )
    y = (
        planar3r.L1 * np.sin(j1)
        + planar3r.L2 * np.sin(j1 + j2)
        + planar3r.L3 * np.sin(j1 + j2 + j3)
    )
    phi = (j1 + j2 + j3) % (2 * np.pi)

    fk = np.zeros_like(theta)

    fk[:, 0] = x
    fk[:, 1] = y
    fk[:, 2] = phi

    return fk


def Jacobian3R(planar3r: Planar3R, theta: np.ndarray) -> np.ndarray:
    """Returns the Jacobian for a 3R planar open chain at theta

    Args:
        planar3r (Planar3R): Robot object (specifies link lengths)
        theta (np.ndarray): (d, 3) shaped np.ndarray of joint angles (in radians). d is the number of timesteps to compute over

    Returns:
        np.ndarray: (d, 3, 3) shaped np.ndarray of jacobians
    """

    if len(theta.shape) == 1:
        j1, j2, j3 = theta[0], theta[1], theta[2]
    else:
        j1, j2, j3 = theta[:, 0], theta[:, 1], theta[:, 2]

    j11 = (
        -planar3r.L1 * np.sin(j1)
        - planar3r.L2 * np.sin(j1 + j2)
        - planar3r.L3 * np.sin(j1 + j2 + j3)
    )
    j12 = -planar3r.L2 * np.sin(j1 + j2) - planar3r.L3 * np.sin(j1 + j2 + j3)
    j13 = -planar3r.L3 * np.sin(j1 + j2 + j3)

    j21 = (
        planar3r.L1 * np.cos(j1)
        + planar3r.L2 * np.cos(j1 + j2)
        + planar3r.L3 * np.cos(j1 + j2 + j3)
    )
    j22 = planar3r.L2 * np.cos(j1 + j2) + planar3r.L3 * np.cos(j1 + j2 + j3)
    j23 = planar3r.L3 * np.cos(j1 + j2 + j3)

    j3x = np.ones_like(j11)

    J = np.zeros((theta.shape[0], 3, 3))

    J[:, 0, 0] = j11
    J[:, 0, 1] = j12
    J[:, 0, 2] = j13

    J[:, 1, 0] = j21
    J[:, 1, 1] = j22
    J[:, 1, 2] = j23

    J[:, 2, 0] = j3x
    J[:, 2, 1] = j3x
    J[:, 2, 2] = j3x

    return J


def MassMatrix(planar3r: Planar3R, theta: np.ndarray, m: float = 1, I: float = 1):
    L1_2 = planar3r.L1**2
    L2_2 = planar3r.L2**2
    L3_2 = planar3r.L3**2

    L1L2C2 = planar3r.L1 * planar3r.L2 * np.cos(theta[:, 1])
    L1L3C23 = planar3r.L1 * planar3r.L3 * np.cos(theta[:, 1] + theta[:, 2])
    L2L3C3 = planar3r.L2 * planar3r.L3 * np.cos(theta[:, 2])

    M = np.zeros((theta.shape[0], 3, 3))

    M[:, 0, 0] = (L1_2 + L2_2 + L3_2 + 2 * L1L2C2 + 2 * L1L3C23 + 2 * L2L3C3) * m + I
    M[:, 1, 1] = (L2_2 + L3_2 + 2 * L2L3C3) * m + I
    M[:, 2, 2] = (L3_2) * m + I

    M[:, 0, 1] = (L2_2 + L3_2 + L1L2C2 + L1L3C23 + 2 * L2L3C3) * m + I
    M[:, 1, 0] = M[:, 0, 1]

    M[:, 0, 2] = (L3_2 + L1L3C23 + L2L3C3) * m + I
    M[:, 2, 0] = M[:, 0, 2]

    M[:, 1, 2] = (L3_2 + L2L3C3) * m + I
    M[:, 2, 1] = M[:, 1, 2]

    return M


def SampleWorkspace(planar3r: Planar3R, nSamples: int = 1) -> np.ndarray:
    """Uniformly randomly sample the workspace of a planar3r robot using rejection sampling

    Args:
        planar3r (Planar3R): Robot object (specifies link lengths)
        nSamples (int, optional): How many unique poses to sample. Defaults to 1.

    Returns:
        np.ndarray: (nSamples, 3) shaped np.ndarray of sampled poses
    """

    return ForwardKinematics(planar3r, np.random.random(size=(nSamples, 3)) * 2 * np.pi)


def SampleAround(planar3r: Planar3R, poses: np.ndarray, radius: np.ndarray = np.pi / 6):
    pose_theta = InverseKinematicsAnalytical(planar3r, poses)

    return ForwardKinematics(
        planar3r, pose_theta + np.random.random(pose_theta.shape) * 2 * radius - radius
    )


def InverseKinematicsAnalytical(planar3r: Planar3R, pose: np.ndarray) -> np.ndarray:
    """Analytical inverse kinematics for a 3R planar open chain robot

    Args:
        planar3r (Planar3R): Robot object (specifies link lengths)
        pose (np.ndarray): (d, 3) shaped np.ndarray of poses (x,y,phi). d is the number of timesteps to compute over


    Returns:
        np.ndarray: (d, 3) shaped np.ndarray of joint angles
    """

    pose = np.array(pose)

    x, y, phi = pose[:, 0], pose[:, 1], pose[:, 2]

    x_star = x - planar3r.L3 * np.cos(phi)
    y_star = y - planar3r.L3 * np.sin(phi)

    r2_mag_2 = x_star**2 + y_star**2
    r2_mag = np.sqrt(r2_mag_2)

    if np.any(
        abs((r2_mag_2 - planar3r.L1**2 - planar3r.L2**2))
        > (2 * planar3r.L1 * planar3r.L2)
    ):

        raise RuntimeError(f"Cannot Solve Analytical Inverse Kinematics")

    theta_2 = np.pi - np.acos(
        -(r2_mag_2 - planar3r.L1**2 - planar3r.L2**2) / (2 * planar3r.L1 * planar3r.L2)
    )

    if np.any(
        abs((planar3r.L2**2 - planar3r.L1**2 - r2_mag_2)) > ((2 * planar3r.L1 * r2_mag))
    ):
        raise RuntimeError(f"Cannot Solve Analytical Kinematics")

    theta_1 = np.atan2(y_star, x_star) - np.acos(
        -(planar3r.L2**2 - planar3r.L1**2 - r2_mag_2) / (2 * planar3r.L1 * r2_mag)
    )
    theta_3 = phi - theta_1 - theta_2

    theta = np.zeros_like(pose)

    theta[:, 0] = theta_1
    theta[:, 1] = theta_2
    theta[:, 2] = theta_3

    return theta


def InverseKinematicsNumerical(
    planar3r: Planar3R,
    initialPose: np.ndarray,
    pose: np.ndarray,
    solverConfig: SolverConfig,
    eps: float = 0.001,
    maxAttempts: int = 10000,
):
    guess = InverseKinematicsAnalytical(planar3r, initialPose)
    err = np.zeros_like(pose)
    i = 0

    while np.any(np.linalg.norm(err, axis=1) > eps) or i == 0:
        guess, new_err = solverConfig.solver(
            planar3r,
            pose,
            guess,
            err,
            **(solverConfig.meta if solverConfig.meta else {}),
        )

        err = new_err

        i += 1
        if i >= maxAttempts:
            return guess, i

    return guess, i


def NewtonSolver(
    planar3r: Planar3R, target: np.ndarray, theta_k: np.ndarray, err_prev: np.ndarray
):
    J = Jacobian3R(planar3r, theta_k)

    J_inv = np.linalg.pinv(J)

    actual = ForwardKinematics(planar3r, theta_k)

    err = target - actual
    err[:, 2] = np.atan2(
        np.sin(err[:, 2]), np.cos(err[:, 2])
    )  # Normalize the difference between [-pi, pi]

    return theta_k + np.einsum("...ij,...j->...i", J_inv, err), err


def ScherzingerSolver(
    planar3r: Planar3R,
    target: np.ndarray,
    theta_k: np.ndarray,
    err_prev: np.ndarray,
    dt: float,
    Kp: np.ndarray,
    Kd: np.ndarray,
):
    guess_fk = ForwardKinematics(planar3r, theta_k)

    err = target - guess_fk
    err[:, 2] = np.atan2(
        np.sin(err[:, 2]), np.cos(err[:, 2])
    )  # Normalize the difference between [-pi, pi]

    err_dot = (err - err_prev) / dt

    f = np.einsum("...ij,...j->...i", Kp, err) + np.einsum(
        "...ij,...j->...i", Kd, err_dot
    )

    Minv = np.linalg.pinv(MassMatrix(planar3r, theta_k))

    J = Jacobian3R(planar3r, theta_k)

    accel = np.einsum("...ij,...jk->...ik", Minv, np.transpose(J, axes=(0, 2, 1)))
    theta_dot_dot = np.einsum("...ij,...j->...i", accel, f)

    return theta_k + 0.25 * dt * dt * theta_dot_dot, err


def DLSSolver(
    planar3r: Planar3R,
    target: np.ndarray,
    theta_k: np.ndarray,
    err_prev: np.ndarray,
    alpha: float = 1,
):
    J = Jacobian3R(planar3r, theta_k)
    JT = np.transpose(J, axes=(0, 2, 1))

    damped = np.einsum("...ij,...jk->...ik", JT, J) + (alpha**2) * np.eye(3)
    inv = np.linalg.inv(damped)

    actual = ForwardKinematics(planar3r, theta_k)
    err = target - actual
    err[:, 2] = np.atan2(
        np.sin(err[:, 2]), np.cos(err[:, 2])
    )  # Normalize the difference between [-pi, pi]

    return (
        theta_k
        + np.einsum("...ij,...j->...i", np.einsum("...ij,...jk->...ik", inv, JT), err),
        err,
    )


def Visualize(
    planar3r: Planar3R,
    theta: np.ndarray,
    title: str = "",
    display: bool = True,
    save_as: str = "",
):
    """Visualize (using matplotlib) a planar 3r robot following a trajectory of joint angles

    Args:
        planar3r (Planar3R): Robot object (specifies link lengths)
        theta (np.ndarray): (d, 3) shaped np.ndarray of joint angles (in radians). d is the number of timesteps to visualize over
    """

    def DrawFrame(
        pose: np.ndarray, ax: axes.Axes
    ) -> tuple[text.Annotation, text.Annotation]:
        L = 1  # arrow length

        origin = (pose[0], pose[1])
        x_endpoint = (pose[0] + L * np.cos(pose[2]), pose[1] + L * np.sin(pose[2]))
        y_endpoint = (pose[0] - L * np.sin(pose[2]), pose[1] + L * np.cos(pose[2]))

        x_arrow = ax.annotate(
            "",
            xytext=origin,
            xy=x_endpoint,
            arrowprops={"arrowstyle": "->", "color": "red"},
        )

        y_arrow = ax.annotate(
            "",
            xytext=origin,
            xy=y_endpoint,
            arrowprops={"arrowstyle": "->", "color": "green"},
        )

        x_arrow.set_zorder(-2)
        y_arrow.set_zorder(-2)

        return x_arrow, y_arrow

    theta = np.array(theta)

    # Compute joint positions for the given joint angles

    ee_pose = ForwardKinematics(planar3r, theta)
    j3_pose = ForwardKinematics(Planar3R(planar3r.L1, planar3r.L2, 0), theta)
    j2_pose = ForwardKinematics(Planar3R(planar3r.L1, 0, 0), theta)

    fig, ax = plt.subplots()

    # Plot initial configuration

    if len(theta.shape) == 1:
        x = [0, j2_pose[0], j3_pose[0], ee_pose[0]]
        y = [0, j2_pose[1], j3_pose[1], ee_pose[1]]
        ee_arrows = DrawFrame(ee_pose, ax)
    else:
        x = [0, j2_pose[0, 0], j3_pose[0, 0], ee_pose[0, 0]]
        y = [0, j2_pose[0, 1], j3_pose[0, 1], ee_pose[0, 1]]
        ee_arrows = DrawFrame(ee_pose[0, :], ax)

    links = ax.plot(x, y, color="black", zorder=-1)[0]
    joints = ax.scatter(x, y, c="blue", zorder=0)

    DrawFrame(np.array([0, 0, 0]), ax)

    # Plot trajectory if not static

    if len(ee_pose.shape) != 1 and ee_pose.shape[1] != 1:
        ax.plot(
            [*ee_pose[:, 0], ee_pose[0, 0]],
            [*ee_pose[:, 1], ee_pose[0, 1]],
            color="black",
            linestyle="--",
            zorder=-3,
            linewidth=0.5,
        )

    # Compute and set the axis bounds

    max_l = planar3r.L1 + planar3r.L2 + planar3r.L3
    buff = 1.5  # length 1 arrows, 0.5 whitespace

    ax.set_xbound(-max_l - buff, max_l + buff)
    ax.set_ybound(-max_l - buff, max_l + buff)
    ax.set_aspect("equal")
    ax.set_title(title)

    # If not static, animate
    if len(ee_pose.shape) != 1 and ee_pose.shape[0] != 1:

        def update(frame):
            x = [0, j2_pose[frame, 0], j3_pose[frame, 0], ee_pose[frame, 0]]
            y = [0, j2_pose[frame, 1], j3_pose[frame, 1], ee_pose[frame, 1]]

            links.set_xdata(x)
            links.set_ydata(y)

            data = np.stack([x, y]).T
            joints.set_offsets(data)

            ee_arrows[0].xy = (
                ee_pose[frame, 0] + np.cos(ee_pose[frame, 2]),
                ee_pose[frame, 1] + np.sin(ee_pose[frame, 2]),
            )
            ee_arrows[0].xyann = (ee_pose[frame, 0], ee_pose[frame, 1])

            ee_arrows[1].xy = (
                ee_pose[frame, 0] - np.sin(ee_pose[frame, 2]),
                ee_pose[frame, 1] + np.cos(ee_pose[frame, 2]),
            )
            ee_arrows[1].xyann = (ee_pose[frame, 0], ee_pose[frame, 1])

        anim = animation.FuncAnimation(
            fig=fig, func=update, frames=ee_pose.shape[0], interval=35
        )

    if save_as != "":
        anim.save(save_as)

    if display:
        plt.show()
