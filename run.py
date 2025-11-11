import typing as tp

import argparse
import tqdm
import matplotlib.pyplot as plt
import numpy as np


def get_mortgage_cashflow(
    periods: int,
    *,
    mortgage_initial: float,
    mortgage_repayment: float,
    interest_rate: float,
):
    all_interest = np.zeros((periods,))
    all_principle = np.zeros((periods,))
    all_mortgage = np.zeros((periods,))

    mortgage = mortgage_initial
    for t in range(periods):
        interest = mortgage * interest_rate
        mortgage += interest
        repayment = min(mortgage_repayment, mortgage)
        mortgage -= repayment
        principle = repayment - interest
        all_mortgage[t] = mortgage
        all_interest[t] = interest
        all_principle[t] = principle
        if mortgage <= 0:
            break

    return (
        all_interest,
        all_principle,
        all_mortgage,
    )


def get_hybrid_cashflow(
    periods_renting: int,
    *,
    rent_initial: float,
    rent_inflation: float,
    home_value_initial: float,
    home_value_inflation: float,
    interest_rate: float,
    ongoing_initial: float,
    ongoing_inflation: float,
    outgoings_total: np.ndarray,
    deposit_initial: float,
    deposit_inflation: float,
    acquisition_initial: float,
    acquisition_inflation: float,
):
    (periods,) = outgoings_total.shape
    ongoing_factor = 1 + ongoing_inflation
    home_value_factor = 1 + home_value_inflation
    deposit_factor = 1 + deposit_inflation
    acquisition_factor = 1 + acquisition_inflation
    home_value_factor = 1 + home_value_inflation

    all_rent = np.zeros((periods,))
    all_ongoing = np.zeros((periods,))
    all_interest = np.zeros((periods,))
    all_principle = np.zeros((periods,))
    all_mortgage = np.zeros((periods,))

    all_rent[:periods_renting] = get_inflated_values(
        periods_renting,
        initial=rent_initial,
        inflation=rent_inflation,
    )

    mortgage = (
        home_value_initial * home_value_factor**periods_renting
        + acquisition_initial * acquisition_factor**periods_renting
        - deposit_initial * deposit_factor**periods_renting
    )
    ongoing = ongoing_initial * ongoing_factor**periods_renting

    for t in range(periods_renting, periods):
        interest = mortgage * interest_rate
        mortgage += interest
        repayment = min(outgoings_total[t] - ongoing, mortgage)

        interest_repayment = min(interest, repayment)
        principle_repayment = repayment - interest_repayment
        mortgage -= repayment
        all_mortgage[t] = mortgage
        all_interest[t] = interest_repayment
        all_principle[t] = principle_repayment
        all_ongoing[t] = ongoing
        ongoing *= ongoing_factor

    all_savings = outgoings_total - (
        all_rent + all_ongoing + all_interest + all_principle
    )
    return (
        all_rent,
        all_ongoing,
        all_interest,
        all_principle,
        all_savings,
        all_mortgage,
    )


def get_inflated_values(
    periods: int,
    *,
    initial: float,
    inflation: float,
):
    return initial * (1 + inflation) ** np.arange(periods)


def get_savings_value(
    *,
    savings: np.ndarray,
    return_rate: float,
    marginal_tax_rate: float,
    super_tax_rate: float,
    use_super: bool = True,
):
    if use_super:
        savings = savings * (1 - super_tax_rate) / (1 - marginal_tax_rate)
    (periods,) = savings.shape
    return_factor = 1 + return_rate
    balance = np.zeros((periods,))
    balance[0] = savings[0]
    for i in range(periods - 1):
        balance[i + 1] = balance[i] * return_factor + savings[i + 1]
    return balance


def get_home_value(
    periods: int,
    *,
    home_value_initial: float,
    home_value_inflation: float,
):
    home_value_factor = 1 + home_value_inflation
    return home_value_initial * home_value_factor ** np.arange(periods)


def do_plot(
    ax: plt.Axes,
    t: np.ndarray,
    layers,
    labels,
    colors,
    ylabel: tp.Optional[str] = None,
    title: tp.Optional[str] = None,
    xlabel: tp.Optional[str] = None,
    plot_alpha: float = 0.9,
    grid_alpha: float = 0.2,
    scale_factor: tp.Optional[float] = None,
    home_value: tp.Optional[np.ndarray] = None,
    ylim: tp.Optional[tp.Tuple[float, float]] = None,
):
    if scale_factor is not None:
        layers = [layer * scale_factor for layer in layers]
        ylim = tuple(y * scale_factor for y in ylim)
    ax.stackplot(t, *layers, labels=labels, colors=colors, alpha=plot_alpha)
    if home_value is not None:
        ax.plot(t, home_value, "--", color="black", label="Home Value")
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend()
    ax.margins(x=0)
    ax.grid(alpha=grid_alpha)


def run(
    start_age: int = 30,
    retirement_age: int = 67,
    loan_years: int = 30,
    periods_per_year: int = 12,
    years_renting: float = 10,
    interest_rate: float = 0.065,
    super_return_rate: float = 0.068,
    deposit_initial: float = 70_000,
    deposit_inflation: float = 0.068,
    ongoing_initial: float = 2_500,
    ongoing_inflation: float = 0.03,
    rent_initial: float = 22_400,
    rent_inflation: float = 0.03,
    home_value_initial: float = 560_000,
    home_value_inflation: float = 0.035,
    acquisition_initial: float = 10_000,
    acquisition_inflation: float = 0.035,
    marginal_tax_rate: float = 0.3,
    super_tax_rate: float = 0.15,
    savings_return_rate: float = 0.03,
    budget_initial: tp.Optional[float] = None,
    owner_saves_excess: bool = True,
    savings_use_super: bool = False,
    merge_figures: bool = False,
):
    years = retirement_age - start_age
    hybrid_periods_renting = int(periods_per_year * years_renting)
    periods = years * periods_per_year
    # periodic rates
    ongoing_inflation /= periods_per_year
    rent_inflation /= periods_per_year
    home_value_inflation /= periods_per_year
    acquisition_inflation /= periods_per_year
    interest_rate /= periods_per_year
    super_return_rate /= periods_per_year
    deposit_inflation /= periods_per_year
    savings_return_rate /= periods_per_year
    # periodic payments
    rent_initial /= periods_per_year
    ongoing_initial /= periods_per_year

    loan_periods = loan_years * periods_per_year
    mortgage_repayment = (
        interest_rate
        * (home_value_initial - deposit_initial + acquisition_initial)
        * (1 + interest_rate) ** loan_periods
        / ((1 + interest_rate) ** loan_periods - 1)
    )

    cumulative_savings_label = (
        "Super Balance" if savings_use_super else "Savings Balance"
    )
    savings_label = "Super Contrib" if savings_use_super else "Savings"

    def get_cumulative_savings(savings: np.ndarray):
        return get_savings_value(
            savings=savings,
            return_rate=(
                super_return_rate if savings_use_super else savings_return_rate
            ),
            marginal_tax_rate=marginal_tax_rate,
            super_tax_rate=super_tax_rate,
            use_super=savings_use_super,
        )

    home_value = get_home_value(
        periods,
        home_value_initial=home_value_initial,
        home_value_inflation=home_value_inflation,
    )

    (
        owner_interest,
        owner_principle,
        owner_mortgage,
    ) = get_mortgage_cashflow(
        periods,
        mortgage_initial=home_value_initial - deposit_initial + acquisition_initial,
        mortgage_repayment=mortgage_repayment,
        interest_rate=interest_rate,
    )
    owner_ongoing = get_inflated_values(
        periods,
        initial=ongoing_initial,
        inflation=ongoing_inflation,
    )
    owner_total = owner_ongoing + owner_interest + owner_principle
    owner_equity = home_value - owner_mortgage

    rent = get_inflated_values(
        periods,
        initial=rent_initial,
        inflation=rent_inflation,
    )

    if budget_initial is None:
        outgoings_total = np.maximum(owner_total, rent)
    else:
        outgoings_total = get_inflated_values(
            periods,
            initial=budget_initial / periods_per_year,
            inflation=rent_inflation,
        )
    renter_savings = outgoings_total - rent

    if owner_saves_excess:
        owner_savings = outgoings_total - owner_total
        owner_cumulative_savings = get_cumulative_savings(owner_savings)
        owner_net_worth = owner_equity + owner_cumulative_savings
    else:
        owner_net_worth = owner_equity
    renter_cumulative_savings = get_cumulative_savings(renter_savings)
    renter_deposit = get_inflated_values(
        periods,
        initial=deposit_initial,
        inflation=deposit_inflation,
    )
    renter_net_worth = renter_cumulative_savings + renter_deposit

    (
        hybrid_rent,
        hybrid_ongoing,
        hybrid_interest,
        hybrid_principle,
        hybrid_savings,
        hybrid_mortgage,
    ) = get_hybrid_cashflow(
        periods_renting=hybrid_periods_renting,
        rent_initial=rent_initial,
        rent_inflation=rent_inflation,
        home_value_initial=home_value_initial,
        home_value_inflation=home_value_inflation,
        interest_rate=interest_rate,
        ongoing_initial=ongoing_initial,
        ongoing_inflation=ongoing_inflation,
        outgoings_total=outgoings_total,
        deposit_initial=deposit_initial,
        deposit_inflation=deposit_inflation,
        acquisition_initial=acquisition_initial,
        acquisition_inflation=acquisition_inflation,
    )
    hybrid_cumulative_savings = get_cumulative_savings(savings=hybrid_savings)
    hybrid_deposit = np.zeros((periods,))
    hybrid_deposit[:hybrid_periods_renting] = get_inflated_values(
        hybrid_periods_renting,
        initial=deposit_initial,
        inflation=deposit_inflation,
    )
    hybrid_equity = np.zeros((periods,))
    hybrid_equity[hybrid_periods_renting:] = (
        home_value[hybrid_periods_renting:] - hybrid_mortgage[hybrid_periods_renting:]
    )

    hybrid_net_worth = hybrid_deposit + hybrid_equity + hybrid_cumulative_savings

    print(f"Owner retirement net worth: ${owner_net_worth[-1]:.0f}")
    print(f"Renter retirement net worth: ${renter_net_worth[-1]:.0f}")
    print(f"Hybrid retirement net worth: ${hybrid_net_worth[-1]:.0f}")
    print(f"Renter - Owner: ${renter_net_worth[-1] - owner_net_worth[-1]:.0f}")
    print(f"Renter / Owner: {renter_net_worth[-1] / owner_net_worth[-1]:.3f}")
    print(f"Owner / Renter: {owner_net_worth[-1] / renter_net_worth[-1]:.3f}")
    print(f"Hybrid - Owner: ${hybrid_net_worth[-1] - owner_net_worth[-1]:.0f}")
    print(f"Hybrid / Owner: {hybrid_net_worth[-1] / owner_net_worth[-1]:.3f}")
    print(f"Owner / Hybrid: {owner_net_worth[-1] / hybrid_net_worth[-1]:.3f}")

    t = np.arange(periods) / periods_per_year + start_age
    cashflow_ylim = (0, max(rent.max(), owner_total.max()) * 1.05)
    net_worth_ylim = (0, max(owner_net_worth.max(), renter_net_worth.max()) * 1.05)

    if merge_figures:
        _, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    else:
        axes = np.stack(
            [
                plt.subplots(1, 2, figsize=(12, 4), layout="constrained")[1]
                for _ in range(2)
            ],
            axis=0,
        )
    to_plot = [
        (owner_ongoing, "Ongoing costs", "#f4b942"),
        (owner_interest, "Interest", "#d95f02"),
        (owner_principle, "Principal", "#1b9e77"),
    ]
    if owner_saves_excess:
        to_plot.append((owner_savings, savings_label, "#377eb8"))
    layers, labels, colors = zip(*to_plot)
    do_plot(
        axes[0, 0],
        t,
        layers,
        labels,
        colors,
        ylabel="Owner",
        title="Cash Flow",
        scale_factor=periods_per_year,
        ylim=cashflow_ylim,
    )
    to_plot = [(owner_equity, "Home Equity", "#66c2a5")]
    if owner_saves_excess:
        to_plot.append((owner_cumulative_savings, cumulative_savings_label, "#fc8d62"))
    layers, labels, colors = zip(*to_plot)
    do_plot(
        axes[0, 1],
        t,
        layers,
        labels,
        colors,
        title="Net Worth",
        home_value=home_value,
        ylim=net_worth_ylim,
    )
    layers, labels, colors = zip(
        (rent, "Rent", "#d90d02"),
        (renter_savings, savings_label, "#377eb8"),
    )
    do_plot(
        axes[1, 0],
        t,
        layers,
        labels,
        colors,
        scale_factor=periods_per_year,
        ylabel="Renter",
        xlabel="Age",
        ylim=cashflow_ylim,
    )
    layers, labels, colors = zip(
        (renter_deposit, "Deposit Value", "#a6cee3"),
        (renter_cumulative_savings, cumulative_savings_label, "#fc8d62"),
    )
    do_plot(
        axes[1, 1],
        t,
        layers,
        labels,
        colors,
        home_value=home_value,
        xlabel="Age",
        ylim=net_worth_ylim,
    )
    # hybrid plots
    layers, labels, colors = zip(
        (hybrid_rent, "Rent", "#d90d02"),
        (hybrid_ongoing, "Ongoing costs", "#f4b942"),
        (hybrid_interest, "Interest", "#d95f02"),
        (hybrid_principle, "Principal", "#1b9e77"),
        (hybrid_savings, savings_label, "#377eb8"),
    )
    _, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    do_plot(
        axes[0],
        t,
        layers,
        labels,
        colors,
        scale_factor=periods_per_year,
        title="Cash Flow",
        xlabel="Age",
        ylim=cashflow_ylim,
    )
    layers, labels, colors = zip(
        (hybrid_deposit, "Deposit Value", "#a6cee3"),
        (hybrid_equity, "Home Equity", "#66c2a5"),
        (hybrid_cumulative_savings, cumulative_savings_label, "#fc8d62"),
    )
    do_plot(
        axes[1],
        t,
        layers,
        labels,
        colors,
        home_value=home_value,
        title="Net Worth",
        xlabel="Age",
        ylim=net_worth_ylim,
    )

    def get_hybrid_final_wealth(periods_renting: int):
        (
            hybrid_rent,
            hybrid_ongoing,
            hybrid_interest,
            hybrid_principle,
            hybrid_savings,
            hybrid_mortgage,
        ) = get_hybrid_cashflow(
            periods_renting=periods_renting,
            rent_initial=rent_initial,
            rent_inflation=rent_inflation,
            home_value_initial=home_value_initial,
            home_value_inflation=home_value_inflation,
            interest_rate=interest_rate,
            ongoing_initial=ongoing_initial,
            ongoing_inflation=ongoing_inflation,
            outgoings_total=outgoings_total,
            deposit_initial=deposit_initial,
            deposit_inflation=deposit_inflation,
            acquisition_initial=acquisition_initial,
            acquisition_inflation=acquisition_inflation,
        )
        del hybrid_rent, hybrid_ongoing, hybrid_interest, hybrid_principle
        hybrid_super = get_cumulative_savings(savings=hybrid_savings)
        hybrid_deposit = np.zeros((periods,))
        hybrid_deposit[:periods_renting] = get_inflated_values(
            periods_renting,
            initial=deposit_initial,
            inflation=deposit_inflation,
        )
        hybrid_equity = np.zeros((periods,))
        hybrid_equity[periods_renting:] = (
            home_value[periods_renting:] - hybrid_mortgage[periods_renting:]
        )
        return hybrid_equity[-1], hybrid_super[-1]

    final_equity = np.zeros((periods,))
    final_super = np.zeros((periods,))
    for i in tqdm.trange(periods):
        equity, super_balance = get_hybrid_final_wealth(i)
        final_equity[i] = equity
        final_super[i] = super_balance

    plt.figure(layout="constrained")
    layers, labels, colors = zip(
        (final_equity, "Home Equity", "#66c2a5"),
        (final_super, "Super Balance", "#fc8d62"),
    )
    do_plot(
        plt.gca(),
        t,
        layers,
        labels,
        colors,
        xlabel="Purchase Age",
        ylabel="Net Worth at Retirement",
        title="Retirement Net Worth vs. Home Purchase Age",
        home_value=np.tile(home_value[-1], (periods,)),
    )

    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retirement-age", type=int, default=67)
    parser.add_argument("--periods-per-year", type=int, default=12)
    parser.add_argument("--years-renting", type=float, default=5)
    parser.add_argument("--interest-rate", type=float, default=0.065)
    parser.add_argument("--super-return-rate", type=float, default=0.068)
    parser.add_argument("--deposit-initial", type=float, default=70_000)
    parser.add_argument("--deposit-inflation", type=float, default=None)
    parser.add_argument("--ongoing-initial", type=float, default=2_500)
    parser.add_argument("--ongoing-inflation", type=float, default=0.03)
    parser.add_argument("--rent-initial", type=float, default=22_400)
    parser.add_argument("--rent-inflation", type=float, default=0.03)
    parser.add_argument("--home-value-initial", type=float, default=560_000)
    parser.add_argument("--home-value-inflation", type=float, default=0.035)
    parser.add_argument("--acquisition-initial", type=float, default=10_000)
    parser.add_argument("--acquisition-inflation", type=float, default=None)
    parser.add_argument("--start-age", type=int, default=30)
    parser.add_argument("--marginal-tax-rate", type=float, default=0.3)
    parser.add_argument("--super-tax-rate", type=float, default=0.15)
    parser.add_argument("--savings-return-rate", type=float, default=0.03)
    parser.add_argument("--budget-initial", type=float, default=None)
    parser.add_argument("--owner-saves-excess", action="store_true")
    parser.add_argument("--savings-use-super", action="store_true")
    parser.add_argument("--merge-figures", action="store_true")
    parser.add_argument("--loan-years", type=int, default=30)
    args = parser.parse_args()
    run(
        retirement_age=args.retirement_age,
        start_age=args.start_age,
        periods_per_year=args.periods_per_year,
        years_renting=args.years_renting,
        interest_rate=args.interest_rate,
        super_return_rate=args.super_return_rate,
        deposit_initial=args.deposit_initial,
        deposit_inflation=args.deposit_inflation or args.super_return_rate,
        ongoing_initial=args.ongoing_initial,
        ongoing_inflation=args.ongoing_inflation,
        rent_initial=args.rent_initial,
        rent_inflation=args.rent_inflation,
        home_value_initial=args.home_value_initial,
        home_value_inflation=args.home_value_inflation,
        acquisition_initial=args.acquisition_initial,
        acquisition_inflation=args.acquisition_inflation or args.home_value_inflation,
        marginal_tax_rate=args.marginal_tax_rate,
        super_tax_rate=args.super_tax_rate,
        savings_return_rate=args.savings_return_rate,
        owner_saves_excess=args.owner_saves_excess,
        savings_use_super=args.savings_use_super,
        merge_figures=args.merge_figures,
        loan_years=args.loan_years,
        budget_initial=args.budget_initial,
    )


if __name__ == "__main__":
    main()
