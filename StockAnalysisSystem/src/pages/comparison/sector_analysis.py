import logging
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

# Import project modules
from StockAnalysisSystem.src.config import SECTOR_MAPPING
from StockAnalysisSystem.src.industry.benchmarks import get_sector_benchmarks
from StockAnalysisSystem.src.industry.sector_mapping import get_sector_companies
from StockAnalysisSystem.src.utils.data_loader import DataLoader
from StockAnalysisSystem.src.utils.financial_data import get_latest, safe_divide
from StockAnalysisSystem.src.utils.visualization import FinancialVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('sector_analysis')


def _activate(state_key):
    """Button callback: keep the results on screen from the next rerun on."""
    st.session_state[state_key] = True


def run_sector_analysis_page():
    """Main function to run the sector analysis page"""
    st.title("Sector Analysis")
    st.markdown("Analyze sector performance, metrics, and key companies to identify investment opportunities.")

    view = st.segmented_control("View", ["Single sector", "Compare sectors", "Macro context"], default="Single sector",
                                key="sector_view", label_visibility="collapsed")
    if view == "Compare sectors":
        from StockAnalysisSystem.src.pages.comparison.sector_compare import render_sector_comparison
        render_sector_comparison()
        return
    if view == "Macro context":
        from StockAnalysisSystem.src.pages.comparison.macro_view import render_macro_context
        render_macro_context()
        return

    # Initialize data loader and visualizer
    data_loader = DataLoader()
    visualizer = FinancialVisualizer(theme="dark")

    # Get available sectors
    sectors = list(SECTOR_MAPPING.keys())

    # Sidebar for sector selection and analysis parameters
    with st.sidebar:
        st.header("Sector Selection")

        # Sector dropdown
        selected_sector = st.selectbox(
            "Select a sector to analyze:",
            options=sectors,
            index=sectors.index("Technology") if "Technology" in sectors else 0
        )

        # Get available subsectors for the selected sector
        subsectors = SECTOR_MAPPING.get(selected_sector, [])

        # If subsectors are available, let user select one
        if subsectors:
            selected_subsector = st.selectbox(
                "Select a subsector (optional):",
                options=["All"] + subsectors
            )
        else:
            selected_subsector = "All"

        # Time period selection
        st.header("Time Period")
        period_options = {
            "1 Month": 30,
            "3 Months": 90,
            "6 Months": 180,
            "1 Year": 365,
            "3 Years": 3 * 365,
            "5 Years": 5 * 365,
            "YTD": (datetime.now() - datetime(datetime.now().year, 1, 1)).days
        }
        selected_period = st.selectbox("Select time period:", list(period_options.keys()))
        days = period_options[selected_period]

        # Number of companies to show
        st.header("Display Options")
        top_n = st.slider("Number of companies to show:", 5, 30, 10)

        # Metrics selection
        st.header("Metrics")

        # Default metrics by category
        metric_categories = {
            "Performance": ["Total Return", "Volatility", "Sharpe Ratio"],
            "Valuation": ["P/E Ratio", "P/S Ratio", "P/B Ratio", "EV/EBITDA"],
            "Profitability": ["Gross Margin", "Operating Margin", "Net Margin", "ROE", "ROA"],
            "Growth": ["Revenue Growth", "EPS Growth"],
            "Financial Health": ["Current Ratio", "Debt/Equity", "Interest Coverage"]
        }

        # Allow selection of metrics by category
        selected_metrics = {}
        for category, metrics in metric_categories.items():
            with st.expander(f"{category} Metrics", expanded=(category == "Performance")):
                selected_metrics[category] = st.multiselect(
                    f"Select {category.lower()} metrics:",
                    options=metrics,
                    default=metrics[:min(3, len(metrics))]  # Default select first 3
                )

        # Analyze button
        if st.button("Analyze Sector", type="primary", key="sector_analyze"):
            st.session_state["sector_analyze_active"] = True
        analyze_button = st.session_state.get("sector_analyze_active", False)

    # Main content area
    if not analyze_button:
        st.info(f"Choose the sector, subsector, period and metrics in the sidebar, then run the analysis for "
                f"**{selected_sector}**. It loads every company of the sector, so a cold run takes a minute.")
        st.button("Analyze sector", type="primary", key="sector_analyze_main", icon=":material/insights:",
                  on_click=_activate, args=("sector_analyze_active",))
    if analyze_button:
        # Display loading message
        with st.spinner(f"Analyzing {selected_sector} sector..."):
            try:
                # Calculate dates
                end_date = datetime.now().strftime('%Y-%m-%d')
                start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

                # Get sector benchmark data (e.g., ETF representing the sector)
                sector_benchmark = get_sector_benchmarks(selected_sector)

                if not sector_benchmark:
                    st.warning(f"No benchmark data available for {selected_sector} sector.")

                # Get companies in the selected sector/subsector
                if selected_subsector != "All":
                    sector_companies = get_sector_companies(selected_sector, subsector=selected_subsector)
                    sector_title = f"{selected_sector} - {selected_subsector}"
                else:
                    sector_companies = get_sector_companies(selected_sector)
                    sector_title = selected_sector

                if not sector_companies:
                    st.error(f"No companies found in {sector_title} sector.")
                    return

                # Display sector header
                st.header(f"{sector_title} Sector Analysis")

                # Display sector metadata
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Sector", selected_sector)
                with col2:
                    st.metric("Subsector", selected_subsector)
                with col3:
                    st.metric("Companies", len(sector_companies))
                with col4:
                    st.metric("Time Period", selected_period)

                # Create tabs for different analyses
                tabs = st.tabs([
                    "Sector Performance",
                    "Key Companies",
                    "Metrics Comparison",
                    "Valuation Heatmap",
                    "Sector notes (static)"
                ])

                # Tab 1: Sector Performance
                with tabs[0]:
                    st.subheader("Sector Performance vs Market")

                    # Load benchmark data (S&P 500 as market proxy)
                    market_data = data_loader.get_historical_prices("SPY", start_date, end_date)

                    # Load sector ETF data if available
                    sector_etf_data = None
                    if sector_benchmark and 'etf' in sector_benchmark:
                        sector_etf_data = data_loader.get_historical_prices(sector_benchmark['etf'], start_date,
                                                                            end_date)

                    # Create performance comparison chart
                    if market_data is not None and not market_data.empty:
                        # Normalize market data
                        market_return = (market_data['Close'] / market_data['Close'].iloc[0] - 1) * 100

                        performance_data = {'SPY': market_return}

                        # Add sector ETF if available
                        if sector_etf_data is not None and not sector_etf_data.empty:
                            sector_return = (sector_etf_data['Close'] / sector_etf_data['Close'].iloc[0] - 1) * 100
                            performance_data[sector_benchmark['etf']] = sector_return

                        # Create chart
                        fig = visualizer.plot_sector_performance(
                            performance_data,
                            {'SPY': 'S&P 500',
                             sector_benchmark['etf']: f"{selected_sector} Sector"} if sector_etf_data is not None else {
                                'SPY': 'S&P 500'},
                            title=f"{selected_sector} Performance vs S&P 500 ({selected_period})",
                            height=500
                        )
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.warning("Could not load market benchmark data.")

                    # Display sector performance metrics
                    st.subheader("Sector Performance Metrics")

                    # Calculate metrics for market
                    market_metrics = {}
                    if market_data is not None and not market_data.empty:
                        market_returns = market_data['Close'].pct_change().dropna()
                        market_metrics = {
                            "Total Return": f"{(market_data['Close'].iloc[-1] / market_data['Close'].iloc[0] - 1) * 100:.2f}%",
                            "Annualized Volatility": f"{market_returns.std() * (252 ** 0.5) * 100:.2f}%",
                            "Sharpe Ratio": f"{((market_data['Close'].iloc[-1] / market_data['Close'].iloc[0] - 1) * 100) / (market_returns.std() * (252 ** 0.5) * 100):.2f}"
                        }

                    # Calculate metrics for sector ETF
                    sector_metrics = {}
                    if sector_etf_data is not None and not sector_etf_data.empty:
                        sector_returns = sector_etf_data['Close'].pct_change().dropna()
                        sector_metrics = {
                            "Total Return": f"{(sector_etf_data['Close'].iloc[-1] / sector_etf_data['Close'].iloc[0] - 1) * 100:.2f}%",
                            "Annualized Volatility": f"{sector_returns.std() * (252 ** 0.5) * 100:.2f}%",
                            "Sharpe Ratio": f"{((sector_etf_data['Close'].iloc[-1] / sector_etf_data['Close'].iloc[0] - 1) * 100) / (sector_returns.std() * (252 ** 0.5) * 100):.2f}"
                        }

                    # Display metrics
                    if market_metrics and sector_metrics:
                        metrics_df = pd.DataFrame({
                            "Metric": list(market_metrics.keys()),
                            "S&P 500": list(market_metrics.values()),
                            f"{selected_sector} Sector": list(sector_metrics.values())
                        })

                        st.dataframe(metrics_df, width="stretch")
                    else:
                        st.warning("Could not calculate performance metrics.")

                # Tab 2: Key Companies
                with tabs[1]:
                    st.subheader(f"Top Companies in {sector_title}")

                    # Load data for sector companies
                    company_data = {}
                    for company in sector_companies[
                                   :min(top_n * 2, len(sector_companies))]:  # Load more than needed in case some fail
                        try:
                            # Get company info
                            company_info = data_loader.get_company_info(company['symbol'])

                            # Get price data
                            price_data = data_loader.get_historical_prices(company['symbol'], start_date, end_date)

                            if company_info and not price_data.empty:
                                # Calculate performance metrics
                                returns = price_data['Close'].pct_change().dropna()
                                total_return = (price_data['Close'].iloc[-1] / price_data['Close'].iloc[0] - 1) * 100
                                volatility = returns.std() * (252 ** 0.5) * 100

                                company_data[company['symbol']] = {
                                    "Name": company_info.get('name', company['name']),
                                    "Symbol": company['symbol'],
                                    "Market Cap": company_info.get('market_cap', 0),
                                    "Current Price": price_data['Close'].iloc[-1],
                                    "Total Return": total_return,
                                    "Volatility": volatility,
                                    "Sharpe Ratio": total_return / volatility if volatility != 0 else 0
                                }
                        except Exception as e:
                            logger.exception(f"Error loading data for {company['symbol']}: {str(e)}")

                    # If we have company data, display it
                    if company_data:
                        # Convert to DataFrame
                        companies_df = pd.DataFrame(list(company_data.values()))

                        # Sort by market cap (descending) and take top N
                        companies_df = companies_df.sort_values("Market Cap", ascending=False).head(top_n)

                        # Format data for display
                        display_df = companies_df.copy()
                        display_df["Market Cap"] = display_df["Market Cap"].apply(
                            lambda x: f"${x / 1e9:.2f}B" if x >= 1e9 else f"${x / 1e6:.2f}M")
                        display_df["Current Price"] = display_df["Current Price"].apply(lambda x: f"${x:.2f}")
                        display_df["Total Return"] = display_df["Total Return"].apply(lambda x: f"{x:.2f}%")
                        display_df["Volatility"] = display_df["Volatility"].apply(lambda x: f"{x:.2f}%")
                        display_df["Sharpe Ratio"] = display_df["Sharpe Ratio"].apply(lambda x: f"{x:.2f}")

                        # Display table
                        st.dataframe(display_df, width="stretch")

                        # Create market cap treemap
                        fig = visualizer.plot_market_cap_treemap(
                            companies_df,
                            title=f"Market Cap Distribution - {sector_title}",
                            height=500
                        )
                        st.plotly_chart(fig, width="stretch")

                        # Create performance comparison chart
                        st.subheader(f"Performance Comparison - Top {min(5, len(companies_df))} Companies")

                        # Get top 5 companies by market cap
                        top_companies = companies_df.head(5)

                        # Load price data and calculate returns
                        performance_data = {}
                        for ticker in top_companies['Symbol']:
                            try:
                                price_data = data_loader.get_historical_prices(ticker, start_date, end_date)
                                if not price_data.empty:
                                    performance_data[ticker] = (price_data['Close'] / price_data['Close'].iloc[
                                        0] - 1) * 100
                            except Exception as e:
                                logger.exception(f"Error loading price data for {ticker}: {str(e)}")

                        # Add sector ETF if available
                        if sector_etf_data is not None and not sector_etf_data.empty:
                            performance_data[sector_benchmark['etf']] = (sector_etf_data['Close'] /
                                                                         sector_etf_data['Close'].iloc[0] - 1) * 100

                        # Create chart
                        if performance_data:
                            # Create name mapping
                            name_mapping = {ticker: row['Name'] for ticker, row in company_data.items() if
                                            ticker in performance_data}
                            if sector_benchmark and 'etf' in sector_benchmark and sector_benchmark[
                                'etf'] in performance_data:
                                name_mapping[sector_benchmark['etf']] = f"{selected_sector} ETF"

                            fig = visualizer.plot_price_comparison(
                                performance_data,
                                name_mapping,
                                title=f"Top Companies Performance ({selected_period})",
                                height=500
                            )
                            st.plotly_chart(fig, width="stretch")
                        else:
                            st.warning("Could not load performance data for companies.")
                    else:
                        st.warning(f"Could not load data for companies in {sector_title} sector.")

                # Tab 3: Metrics Comparison
                with tabs[2]:
                    st.subheader(f"Financial Metrics Comparison - {sector_title}")

                    # Get financial data for top companies
                    if company_data:
                        # Sort companies by market cap and get top N
                        top_companies = sorted(company_data.values(), key=lambda x: x.get('Market Cap', 0),
                                               reverse=True)[:top_n]
                        top_tickers = [company['Symbol'] for company in top_companies]

                        # Load financial metrics for these companies
                        metrics_data = {}
                        for ticker in top_tickers:
                            try:
                                # Load financial statements
                                income_stmt = data_loader.get_financial_statements(ticker, 'income', 'annual')
                                balance_sheet = data_loader.get_financial_statements(ticker, 'balance', 'annual')

                                # Calculate key metrics (alias-based lookups match yfinance row names)
                                if not income_stmt.empty and not balance_sheet.empty:
                                    revenue = get_latest(income_stmt, "revenue")
                                    net_income = get_latest(income_stmt, "net_income")
                                    equity = get_latest(balance_sheet, "total_equity")
                                    positive_equity = equity if equity and equity > 0 else None
                                    positive_revenue = revenue if revenue and revenue > 0 else None
                                    market_cap = company_data[ticker].get('Market Cap')

                                    candidates = {
                                        'Gross Margin': safe_divide(get_latest(income_stmt, "gross_profit"),
                                                                    positive_revenue),
                                        'Operating Margin': safe_divide(get_latest(income_stmt, "operating_income"),
                                                                        positive_revenue),
                                        'Net Margin': safe_divide(net_income, positive_revenue),
                                        'ROE': safe_divide(net_income, positive_equity),
                                        'ROA': safe_divide(net_income, get_latest(balance_sheet, "total_assets")),
                                        'Current Ratio': safe_divide(get_latest(balance_sheet, "current_assets"),
                                                                     get_latest(balance_sheet, "current_liabilities")),
                                        'Debt/Equity': safe_divide(get_latest(balance_sheet, "total_debt"),
                                                                   positive_equity),
                                        'P/E Ratio': safe_divide(market_cap, net_income)
                                        if net_income and net_income > 0 else None,
                                        'P/S Ratio': safe_divide(market_cap, positive_revenue),
                                        'P/B Ratio': safe_divide(market_cap, positive_equity),
                                    }
                                    metrics = {k: v for k, v in candidates.items() if v is not None}

                                    # Add to data
                                    metrics_data[ticker] = metrics
                            except Exception as e:
                                logger.exception(f"Error loading financial data for {ticker}: {str(e)}")

                        # If we have metrics data, display it
                        if metrics_data:
                            # Convert to DataFrame
                            metrics_df = pd.DataFrame(metrics_data)

                            # Replace ticker symbols with company names
                            name_mapping = {company['Symbol']: company['Name'] for company in top_companies}
                            metrics_df.columns = [name_mapping.get(col, col) for col in metrics_df.columns]

                            # Create tabs for metric categories
                            metric_tabs = st.tabs(["Profitability", "Returns", "Valuation", "Liquidity/Leverage"])

                            # Tab for profitability metrics
                            with metric_tabs[0]:
                                st.subheader("Profitability Metrics")

                                # Filter for profitability metrics
                                profitability_metrics = ['Gross Margin', 'Operating Margin', 'Net Margin']
                                prof_df = metrics_df.loc[metrics_df.index.intersection(profitability_metrics)]

                                if not prof_df.empty:
                                    # Format as percentages
                                    prof_df = prof_df * 100

                                    # Create heatmap
                                    fig = visualizer.plot_metrics_heatmap(
                                        prof_df.T,
                                        title="Profitability Metrics (%)",
                                        height=600,
                                        is_percent=True
                                    )
                                    st.plotly_chart(fig, width="stretch")

                                    # Display table
                                    st.dataframe(prof_df.T.style.format("{:.2f}%"), width="stretch")
                                else:
                                    st.warning("No profitability metrics available.")

                            # Tab for return metrics
                            with metric_tabs[1]:
                                st.subheader("Return Metrics")

                                # Filter for return metrics
                                return_metrics = ['ROE', 'ROA']
                                ret_df = metrics_df.loc[metrics_df.index.intersection(return_metrics)]

                                if not ret_df.empty:
                                    # Format as percentages
                                    ret_df = ret_df * 100

                                    # Create heatmap
                                    fig = visualizer.plot_metrics_heatmap(
                                        ret_df.T,
                                        title="Return Metrics (%)",
                                        height=600,
                                        is_percent=True
                                    )
                                    st.plotly_chart(fig, width="stretch")

                                    # Display table
                                    st.dataframe(ret_df.T.style.format("{:.2f}%"), width="stretch")
                                else:
                                    st.warning("No return metrics available.")

                            # Tab for valuation metrics
                            with metric_tabs[2]:
                                st.subheader("Valuation Metrics")

                                # Filter for valuation metrics
                                valuation_metrics = ['P/E Ratio', 'P/S Ratio', 'P/B Ratio']
                                val_df = metrics_df.loc[metrics_df.index.intersection(valuation_metrics)]

                                if not val_df.empty:
                                    # Create heatmap
                                    fig = visualizer.plot_metrics_heatmap(
                                        val_df.T,
                                        title="Valuation Metrics",
                                        height=600,
                                        colorscale="RdBu_r"
                                        # Reversed so higher values are red (potentially overvalued)
                                    )
                                    st.plotly_chart(fig, width="stretch")

                                    # Display table
                                    st.dataframe(val_df.T.style.format("{:.2f}x"), width="stretch")
                                else:
                                    st.warning("No valuation metrics available.")

                            # Tab for liquidity/leverage metrics
                            with metric_tabs[3]:
                                st.subheader("Liquidity & Leverage Metrics")

                                # Filter for liquidity/leverage metrics
                                liq_lev_metrics = ['Current Ratio', 'Debt/Equity']
                                ll_df = metrics_df.loc[metrics_df.index.intersection(liq_lev_metrics)]

                                if not ll_df.empty:
                                    # Create heatmap
                                    fig = visualizer.plot_metrics_heatmap(
                                        ll_df.T,
                                        title="Liquidity & Leverage Metrics",
                                        height=600
                                    )
                                    st.plotly_chart(fig, width="stretch")

                                    # Display table
                                    st.dataframe(ll_df.T.style.format("{:.2f}x"), width="stretch")
                                else:
                                    st.warning("No liquidity or leverage metrics available.")
                        else:
                            st.warning("Could not load financial metrics for companies.")
                    else:
                        st.warning("No company data available for metrics comparison.")

                # Tab 4: Valuation Heatmap
                with tabs[3]:
                    st.subheader(f"Sector Valuation Heatmap - {sector_title}")

                    # Get valuation data for top companies by market cap
                    if company_data:
                        # Sort by market cap and get top companies
                        top_companies = sorted(company_data.values(), key=lambda x: x.get('Market Cap', 0),
                                               reverse=True)[:min(20, len(company_data))]

                        # Prepare data for heatmap
                        heatmap_data = []

                        for company in top_companies:
                            ticker = company['Symbol']

                            try:
                                # Get company P/E, P/S, P/B, and EV/EBITDA if available
                                ratios = data_loader.get_financial_ratios(ticker)

                                if ratios and 'valuation' in ratios:
                                    heatmap_data.append({
                                        'Company': company['Name'],
                                        'Symbol': ticker,
                                        'Market Cap': company['Market Cap'],
                                        'P/E': ratios['valuation'].get('pe_ratio'),
                                        'P/S': ratios['valuation'].get('ps_ratio'),
                                        'P/B': ratios['valuation'].get('pb_ratio'),
                                        'EV/EBITDA': ratios['valuation'].get('ev_ebitda')
                                    })
                            except Exception as e:
                                logger.exception(f"Error loading ratios for {ticker}: {str(e)}")

                        # If we have heatmap data, create visualization
                        if heatmap_data:
                            # Convert to DataFrame
                            heatmap_df = pd.DataFrame(heatmap_data)

                            # Format market cap for display
                            heatmap_df['Market Cap (Formatted)'] = heatmap_df['Market Cap'].apply(
                                lambda x: f"${x / 1e9:.2f}B" if x >= 1e9 else f"${x / 1e6:.2f}M"
                            )

                            # Create heatmap
                            fig = visualizer.plot_valuation_sector_heatmap(
                                heatmap_df,
                                title=f"{sector_title} Valuation Heatmap",
                                height=800
                            )
                            st.plotly_chart(fig, width="stretch")

                            # Display valuation metrics table
                            st.subheader("Valuation Metrics Table")

                            # Format data for display
                            display_df = heatmap_df[['Company', 'Symbol', 'Market Cap (Formatted)', 'P/E', 'P/S', 'P/B',
                                                     'EV/EBITDA']].copy()

                            # Format numeric columns
                            for col in ['P/E', 'P/S', 'P/B', 'EV/EBITDA']:
                                display_df[col] = display_df[col].apply(
                                    lambda x: f"{x:.2f}x" if pd.notnull(x) else "N/A")

                            st.dataframe(display_df, width="stretch")
                        else:
                            st.warning("Could not load valuation data for sector companies.")
                    else:
                        st.warning("No company data available for valuation analysis.")

                # Tab 5: Sector Outlook
                with tabs[4]:
                    st.subheader(f"{sector_title}: sector notes")
                    st.caption("Static reference notes written into the app (value drivers, risks, typical "
                               "themes). They are not computed from current data and are not a forecast.")

                    from StockAnalysisSystem.src.config import normalize_sector
                    from StockAnalysisSystem.src.pages.company_analysis.sector_valuation import (
                        SECTOR_CONSIDERATIONS,
                    )

                    considerations = SECTOR_CONSIDERATIONS.get(normalize_sector(selected_sector), [])
                    if considerations:
                        st.markdown("### Key Value Drivers and Risks")
                        st.markdown("\n".join(f"- {line}" for line in considerations))

                    # Display sector benchmark information
                    if sector_benchmark:
                        # Show sector description
                        if 'description' in sector_benchmark:
                            st.markdown("### Sector Overview")
                            st.markdown(sector_benchmark['description'])

                        # Show key drivers
                        if 'key_drivers' in sector_benchmark:
                            st.markdown("### Key Drivers")
                            for driver in sector_benchmark['key_drivers']:
                                st.markdown(f"- **{driver['name']}**: {driver['description']}")

                        # Show sector trends
                        if 'trends' in sector_benchmark:
                            st.markdown("### Current Trends")
                            for trend in sector_benchmark['trends']:
                                st.markdown(f"- **{trend['name']}**: {trend['description']}")

                        # Show sector risks
                        if 'risks' in sector_benchmark:
                            st.markdown("### Key Risks")
                            for risk in sector_benchmark['risks']:
                                st.markdown(f"- **{risk['name']}**: {risk['description']}")

                        # Show sector recommendations
                        if 'outlook' in sector_benchmark:
                            st.markdown("### Editorial view (static)")
                            outlook = sector_benchmark['outlook']

                            # Display sentiment
                            sentiment = outlook.get('sentiment', 'Neutral')
                            sentiment_color = {
                                'Positive': '#74f174',  # Green
                                'Neutral': '#fff59d',  # Yellow
                                'Negative': '#faa1a4'  # Red
                            }.get(sentiment, '#fff59d')

                            st.markdown(
                                f"<div style='background-color: {sentiment_color}; padding: 10px; border-radius: 5px; margin: 10px 0;'>"
                                f"<h4 style='color: #121212; text-align: center;'>Outlook: {sentiment}</h4>"
                                f"</div>",
                                unsafe_allow_html=True
                            )

                            # Display outlook details
                            if 'details' in outlook:
                                st.markdown(outlook['details'])

                            # Display investment recommendations
                            if 'recommendations' in outlook:
                                st.markdown("#### Investment Recommendations")
                                for rec in outlook['recommendations']:
                                    st.markdown(f"- {rec}")
                    else:
                        st.info(
                            f"Sector information for {selected_sector} is not available. Please select another sector.")

                        # Display placeholder sector outlook
                        st.markdown("""
                        ### Generic Sector Analysis

                        This section would typically contain:

                        1. A thorough analysis of the sector's current state
                        2. Key industry trends and growth projections
                        3. Regulatory environment and potential changes
                        4. Competitive landscape analysis
                        5. Technology disruption potential
                        6. Investment recommendations based on sector outlook

                        For a complete sector analysis, please check financial research platforms or analyst reports that specialize in this sector.
                        """)
            except Exception as e:  # noqa: BLE001 - UI boundary: report the failure instead of crashing the page
                st.error(f"An error occurred during sector analysis: {str(e)}")
                logger.error(f"Error in sector analysis: {str(e)}")


# For direct execution
if __name__ == "__main__":
    run_sector_analysis_page()
