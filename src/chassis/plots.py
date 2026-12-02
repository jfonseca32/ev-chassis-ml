"""Plot solver outputs on caller-provided Matplotlib axes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from matplotlib.axes import Axes

from chassis.metrics import BendingMomentAxis
from chassis.results import CaseResult, LinearResult, MemberSample


class BasePlotter(ABC):
    """Define one operation for drawing on existing axes."""

    @abstractmethod
    def plot(self, *, ax: Axes) -> None:
        """Draw the configured plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axes.
        """


@dataclass(kw_only=True)
class XYPlotter(BasePlotter):
    """Draw a line through paired x and y values.

    Parameters
    ----------
    result : LinearResult or CaseResult
        Solved simulation or selected case underlying the plotted values.
    x, y : tuple of float
        Horizontal and vertical data in plotting order.
    xlabel, ylabel : str
        Axis labels, including units when applicable.
    """

    result: LinearResult | CaseResult
    x: tuple[float, ...]
    y: tuple[float, ...]
    xlabel: str
    ylabel: str

    def plot(self, *, ax: Axes) -> None:
        """Draw and label the line on the supplied axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axes.
        """
        ax.plot(self.x, self.y)
        ax.set_xlabel(self.xlabel)
        ax.set_ylabel(self.ylabel)


class PlotMemberMoment(XYPlotter):
    """Plot sampled bending moments and annotate a precomputed peak.

    Parameters
    ----------
    result : CaseResult
        Solved case containing the selected member.
    member_id : str
        ID of the member to plot.
    component : {"My", "Mz"}
        Local moment component in newton-meters.
    peak : MemberSample
        Governing sample calculated for the same case, member, and component.
    """

    def __init__(
        self,
        *,
        result: CaseResult,
        member_id: str,
        component: BendingMomentAxis,
        peak: MemberSample,
    ) -> None:
        """Prepare the curve and store the supplied annotation coordinates.

        Parameters
        ----------
        result : CaseResult
            Solved case containing the member's samples.
        member_id : str
            Member whose samples form the curve.
        component : {"My", "Mz"}
            Local bending moment component.
        peak : MemberSample
            Already calculated sample to annotate.

        Raises
        ------
        KeyError
            If the member is unknown.
        ValueError
            If the supplied peak is outside the member's samples.
        """
        samples = result.members[member_id]
        if peak not in samples:
            raise ValueError(f"peak must be a sample of member {member_id!r}")

        component_index = {"My": 1, "Mz": 2}[component]
        self.peak = peak
        self.peak_moment_nm = peak.moment_nm[component_index]
        super().__init__(
            result=result,
            x=tuple(sample.distance_from_start_m for sample in samples),
            y=tuple(sample.moment_nm[component_index] for sample in samples),
            xlabel="Distance from member start (m)",
            ylabel=f"{component} (N·m)",
        )

    def plot(self, *, ax: Axes) -> None:
        """Draw the curve and annotate the supplied peak.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axes.
        """
        super().plot(ax=ax)
        ax.annotate(
            f"{self.peak_moment_nm:.3g} N·m",
            xy=(self.peak.distance_from_start_m, self.peak_moment_nm),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            arrowprops={"arrowstyle": "-"},
        )
