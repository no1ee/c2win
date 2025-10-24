"""
Main training script for neural network trading simulation.

This script implements a hybrid approach:
1. Download real ETH/USD historical data
2. Use backward tracing to identify hindsight-optimal trades
3. Perform statistical analysis on these trades
4. Pretrain neural network on optimal actions (supervised learning)
5. Fine-tune with reinforcement learning
6. Visualize and evaluate performance
"""

import argparse
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Import our modules
from src.environment.data_loader import ETHDataLoader
from src.environment.trading_env import TradingEnvironment
from src.analysis.backward_tracer import BackwardTracer
from src.agents.hybrid_agent import HybridTradingAgent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train neural network for profitable trading'
    )

    # Data arguments
    parser.add_argument(
        '--start-date',
        type=str,
        default='2023-01-01',
        help='Start date for data download (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--interval',
        type=str,
        default='1h',
        choices=['1m', '5m', '15m', '30m', '1h', '1d'],
        help='Data interval'
    )
    parser.add_argument(
        '--data-source',
        type=str,
        default='yahoo',
        choices=['yahoo', 'binance'],
        help='Data source'
    )
    parser.add_argument(
        '--force-download',
        action='store_true',
        help='Force fresh data download'
    )

    # Backward tracing arguments
    parser.add_argument(
        '--min-profit',
        type=float,
        default=1.0,
        help='Minimum profit percentage for optimal trades'
    )
    parser.add_argument(
        '--max-holding',
        type=int,
        default=100,
        help='Maximum holding period for trades'
    )

    # Training arguments
    parser.add_argument(
        '--pretrain-epochs',
        type=int,
        default=50,
        help='Epochs for supervised pretraining'
    )
    parser.add_argument(
        '--rl-episodes',
        type=int,
        default=100,
        help='Episodes for RL fine-tuning'
    )
    parser.add_argument(
        '--initial-balance',
        type=float,
        default=10000,
        help='Initial trading balance'
    )
    parser.add_argument(
        '--skip-pretrain',
        action='store_true',
        help='Skip supervised pretraining'
    )
    parser.add_argument(
        '--skip-rl',
        action='store_true',
        help='Skip RL training'
    )

    # Visualization arguments
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Show visualizations'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save plots to files'
    )

    # Model save/load
    parser.add_argument(
        '--save-model',
        type=str,
        default=None,
        help='Path to save trained model'
    )
    parser.add_argument(
        '--load-model',
        type=str,
        default=None,
        help='Path to load pretrained model'
    )

    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_args()

    print("\n" + "="*80)
    print(" "*20 + "NEURAL TRADING SIMULATION")
    print(" "*15 + "Backward Tracing + Reinforcement Learning")
    print("="*80 + "\n")

    # Step 1: Download and prepare data
    print("STEP 1: DATA ACQUISITION")
    print("-" * 80)

    loader = ETHDataLoader(data_dir="data")

    if args.data_source == 'yahoo':
        df = loader.download_and_cache(
            source="yahoo",
            start_date=args.start_date,
            interval=args.interval,
            force_refresh=args.force_download
        )
    else:
        df = loader.download_and_cache(
            source="binance",
            timeframe=args.interval,
            limit=1000,
            force_refresh=args.force_download
        )

    # Add technical indicators
    train_df, test_df = loader.prepare_training_data(df, train_split=0.8)

    # Print data summary
    summary = loader.get_data_summary(df)
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    # Step 2: Backward tracing - Find optimal trades
    print("\n" + "="*80)
    print("STEP 2: BACKWARD TRACING - IDENTIFY OPTIMAL TRADES")
    print("-" * 80)

    tracer = BackwardTracer(
        df=train_df,
        min_profit_pct=args.min_profit,
        max_holding_period=args.max_holding,
        commission_rate=0.001
    )

    # Find all optimal trades
    optimal_trades = tracer.find_all_optimal_trades()

    # Analyze trades
    trade_stats = tracer.analyze_optimal_trades()

    # Visualize optimal trades
    if args.visualize or args.save_plots:
        print("\nGenerating visualization of optimal trades...")
        save_path = "data/optimal_trades.png" if args.save_plots else None
        tracer.visualize_optimal_trades(
            start_idx=0,
            end_idx=min(2000, len(train_df)),  # Show first 2000 steps
            save_path=save_path
        )

    # Step 3: Statistical analysis
    print("\n" + "="*80)
    print("STEP 3: STATISTICAL ANALYSIS OF OPTIMAL TRADES")
    print("-" * 80)

    # Train statistical model to predict optimal actions
    print("\nTraining XGBoost model to predict optimal actions...")
    xgb_results = tracer.train_action_predictor(model_type='xgboost')

    print("\nTraining Random Forest model...")
    tracer_rf = BackwardTracer(df=train_df, min_profit_pct=args.min_profit)
    tracer_rf.all_optimal_trades = optimal_trades  # Reuse found trades
    rf_results = tracer_rf.train_action_predictor(model_type='random_forest')

    print("\nModel Comparison:")
    print(f"  XGBoost - Train: {xgb_results['train_accuracy']:.4f}, Test: {xgb_results['test_accuracy']:.4f}")
    print(f"  Random Forest - Train: {rf_results['train_accuracy']:.4f}, Test: {rf_results['test_accuracy']:.4f}")

    # Step 4: Train hybrid neural network agent
    print("\n" + "="*80)
    print("STEP 4: NEURAL NETWORK TRAINING")
    print("-" * 80)

    # Create trading environment
    env = TradingEnvironment(
        df=train_df,
        initial_balance=args.initial_balance,
        commission_rate=0.001,
        leverage=1.0,
        window_size=50
    )

    # Initialize or load agent
    if args.load_model:
        print(f"\nLoading pretrained model from {args.load_model}...")
        agent = HybridTradingAgent.load(args.load_model)
    else:
        print("\nInitializing new agent...")
        agent = HybridTradingAgent(
            state_shape=env.observation_space.shape,
            n_actions=env.action_space.n,
            learning_rate=0.001,
            gamma=0.95,
            epsilon=1.0
        )

        # Phase 1: Supervised pretraining from optimal trades
        if not args.skip_pretrain:
            pretrain_history = agent.pretrain_from_optimal_trades(
                backward_tracer=tracer,
                epochs=args.pretrain_epochs,
                batch_size=32
            )

    # Phase 2: Reinforcement learning fine-tuning
    if not args.skip_rl:
        episode_stats = agent.train(
            env=env,
            episodes=args.rl_episodes,
            update_target_every=10,
            verbose=True
        )

        # Plot training progress
        if args.visualize or args.save_plots:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Returns
            returns = [s['total_return_pct'] for s in episode_stats]
            axes[0, 0].plot(returns)
            axes[0, 0].set_title('Episode Returns')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Return (%)')
            axes[0, 0].grid(True, alpha=0.3)

            # Sharpe ratio
            sharpes = [s['sharpe_ratio'] for s in episode_stats]
            axes[0, 1].plot(sharpes)
            axes[0, 1].set_title('Sharpe Ratio')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Sharpe Ratio')
            axes[0, 1].grid(True, alpha=0.3)

            # Win rate
            win_rates = [s['win_rate'] for s in episode_stats]
            axes[1, 0].plot(win_rates)
            axes[1, 0].set_title('Win Rate')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Win Rate (%)')
            axes[1, 0].grid(True, alpha=0.3)

            # Epsilon decay
            epsilons = [s['epsilon'] for s in episode_stats]
            axes[1, 1].plot(epsilons)
            axes[1, 1].set_title('Exploration Rate (Epsilon)')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Epsilon')
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()

            if args.save_plots:
                plt.savefig('data/training_progress.png', dpi=300, bbox_inches='tight')
                print("\nTraining progress saved to data/training_progress.png")

            if args.visualize:
                plt.show()

    # Step 5: Evaluate on test data
    print("\n" + "="*80)
    print("STEP 5: EVALUATION ON TEST DATA")
    print("-" * 80)

    test_env = TradingEnvironment(
        df=test_df,
        initial_balance=args.initial_balance,
        commission_rate=0.001,
        leverage=1.0,
        window_size=50
    )

    # Run evaluation episode
    state, _ = test_env.reset()
    total_reward = 0
    done = False
    truncated = False

    while not (done or truncated):
        action = agent.act(state, training=False)  # No exploration
        state, reward, done, truncated, info = test_env.step(action)
        total_reward += reward

    # Get final performance
    test_performance = test_env.get_episode_performance()

    print("\nTest Set Performance:")
    print(f"  Total Return: ${test_performance['total_return']:.2f} ({test_performance['total_return_pct']:.2f}%)")
    print(f"  Sharpe Ratio: {test_performance['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: ${test_performance['max_drawdown']:.2f} ({test_performance['max_drawdown_pct']:.2f}%)")
    print(f"  Win Rate: {test_performance['win_rate']:.2f}%")
    print(f"  Profit Factor: {test_performance['profit_factor']:.2f}")
    print(f"  Total Trades: {test_performance['total_trades']}")
    print(f"  Winning Trades: {test_performance['winning_trades']}")
    print(f"  Losing Trades: {test_performance['losing_trades']}")
    print(f"  Avg Win: ${test_performance['avg_win']:.2f}")
    print(f"  Avg Loss: ${test_performance['avg_loss']:.2f}")
    print(f"  Total Commission: ${test_performance['total_commission']:.2f}")

    # Compare with buy-and-hold
    buy_hold_return = ((test_df['close'].iloc[-1] / test_df['close'].iloc[0]) - 1) * 100
    print(f"\nBuy-and-Hold Return: {buy_hold_return:.2f}%")
    print(f"Strategy Outperformance: {test_performance['total_return_pct'] - buy_hold_return:.2f}%")

    # Save model
    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) if os.path.dirname(args.save_model) else '.', exist_ok=True)
        agent.save(args.save_model)

    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
