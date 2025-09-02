# Fantasy Football Analysis System

A comprehensive Python-based fantasy football analysis system that builds a local SQLite database of NFL player and team statistics from ESPN's API and provides detailed analysis and draft recommendations.

## 🏈 System Overview

This system consists of three main components:

### 1. **Database Builder** (`build_nfl_database.py`)
- Fetches NFL player and team data from ESPN's API for 2023 and 2024 seasons
- Stores comprehensive fantasy-relevant statistics in SQLite database
- Calculates fantasy points using standard scoring rules
- Handles rate limiting and error recovery

### 2. **Fantasy Analysis** (`analyze_fantasy_players.py`) 
- Comprehensive position-by-position analysis
- Top performer rankings by fantasy points
- Breakout player identification (2023 vs 2024 comparison)
- Value pick recommendations
- Team defense rankings

### 3. **Draft Advisor** (`draft_advisor.py`)
- Interactive draft simulation
- Real-time draft recommendations based on value and positional need
- PPR/Standard scoring support
- Customizable league settings
- Position scarcity adjustments

## 🚀 Quick Start

### 1. Build the Database
```bash
python build_nfl_database.py
```
*Note: This takes 15-20 minutes to collect all data from ESPN's API*

### 2. Run Analysis
```bash
python analyze_fantasy_players.py
```

### 3. Get Draft Advice
```bash
# Simple analysis
python draft_advisor.py

# Snake draft simulation (starting in position 3 of 12-team league)
python draft_advisor.py --simulate --draft-position 3

# Custom draft simulation (specific pick positions)
python draft_advisor.py --simulate --my-picks 3 22 27 46 51 70 75 94
```

## 📊 Sample Analysis Output

```
🏆 TOP RBs (2023)
----------------------------------------
 1. Travis Etienne Jr.   (Jacksonville Jaguars) -  278.4 pts (16.4/game)
 2. Raheem Mostert       (Las Vegas Raiders) -  267.7 pts (17.8/game)
 3. Joe Mixon            (Houston Texans ) -  265.0 pts (15.6/game)
 4. Kyren Williams       (Los Angeles Rams) -  253.0 pts (21.1/game)
 5. Bijan Robinson       (Atlanta Falcons) -  246.3 pts (14.5/game)

🛡️  TOP DEFENSES (2023)
----------------------------------------
 1. Dallas Cowboys       -  146.0 pts
 2. Miami Dolphins       -  144.0 pts  
 3. Baltimore Ravens     -  138.0 pts
```

## 🎯 Draft Simulation Features

- **Smart Recommendations**: Considers player value, positional need, and scarcity
- **Round-Based Strategy**: Adjusts recommendations based on draft round
- **Position Flexibility**: Accounts for FLEX positions (RB/WR/TE)
- **Real-Time Updates**: Tracks drafted players and adjusts recommendations

```
Round 1, Pick 3 (Overall #3)
🎯 YOUR PICK!
Top Recommendations:
1. Christian McCaffrey     RB  (San Francisco 49ers) - 24.5 PPG
   Reasoning: High scoring potential; Fills RB need; RB scarcity - draft early; Durable
```

## 📈 Key Statistics Tracked

### Player Stats
- **QB**: Passing yards/TDs/INTs, rushing yards/TDs, QBR, completion %
- **RB**: Rushing yards/TDs/attempts, receiving yards/TDs/catches, fumbles
- **WR/TE**: Receiving yards/TDs/catches, targets, average per catch
- **K**: Field goals made/attempted, extra points
- **Defense**: Sacks, INTs, fumble recoveries, defensive TDs, points allowed

### Advanced Metrics
- Fantasy points per game
- Projected season totals  
- Position scarcity scoring
- Durability ratings (games played)
- Year-over-year breakout analysis

## ⚙️ Configuration Options

### Draft Advisor Settings
```python
advisor = FantasyDraftAdvisor(
    league_size=12,        # Number of teams
    ppr=True              # Points Per Reception scoring
)
```

### Roster Requirements
- **Starters**: 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX, 1 K, 1 DEF
- **Bench**: 6 players
- **Total**: 15-round draft

### Fantasy Scoring (Standard)
- **Passing**: 1pt/25yds, 6pts/TD, -2pts/INT
- **Rushing**: 1pt/10yds, 6pts/TD
- **Receiving**: 1pt/rec (PPR), 1pt/10yds, 6pts/TD  
- **Kicking**: 3pts/FG, 1pt/XP
- **Defense**: 1pt/sack, 2pts/INT, 2pts/fumble recovery, 6pts/TD

## 🔧 Technical Details

### Database Schema
- `nfl_players`: Individual player statistics and fantasy points
- `nfl_team_defense`: Team defensive stats and fantasy scoring

### API Integration
- ESPN Core API endpoints for NFL data
- Rate limiting (0.1s between requests)
- Error handling for missing data
- Supports multiple seasons (2023, 2024)

### Dependencies
- `requests`: API calls
- `sqlite3`: Database storage
- `pandas`: Data analysis
- `argparse`: Command-line interface

## 🏆 Use Cases

1. **Pre-Draft Preparation**: Analyze player rankings and identify value picks
2. **Live Draft Support**: Get real-time recommendations during your draft
3. **Trade Analysis**: Compare player values and identify targets
4. **Waiver Wire**: Find breakout players and sleepers
5. **League Research**: Understand position depth and scarcity

## 🔮 Future Enhancements

- **Injury Analysis**: Integrate injury reports and player health data
- **Matchup Analysis**: Weekly opponent strength rankings
- **Projection Models**: Custom statistical projections 
- **Trade Calculator**: Multi-player trade analysis
- **Web Interface**: Browser-based draft board
- **Real-time Updates**: Live stat tracking during NFL season

## 📝 Example Workflow

```bash
# 1. Build comprehensive database
python build_nfl_database.py

# 2. Review top players at each position  
python analyze_fantasy_players.py

# 3. Practice draft scenarios (snake draft from position 8)
python draft_advisor.py --simulate --draft-position 8

# 4. Use live during your draft
python draft_advisor.py --league-size 10 --ppr
```

This system gives you a significant competitive advantage by combining comprehensive historical data with intelligent draft strategy recommendations. The modular design makes it easy to customize for your specific league settings and scoring system.

**Ready to dominate your fantasy draft! 🏆**