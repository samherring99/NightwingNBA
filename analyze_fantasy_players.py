import sqlite3
import pandas as pd
from typing import Dict, List, Tuple

# Connect to the NFL database
conn = sqlite3.connect('nfl_datastore.db')

def get_top_players_by_position(position: str, season: int = 2024, limit: int = 20) -> pd.DataFrame:
    """Get top players by position ranked by fantasy points"""
    
    query = '''
        SELECT 
            player_name,
            team_name,
            position,
            games_played,
            fantasy_points,
            CASE 
                WHEN games_played > 0 THEN fantasy_points / games_played 
                ELSE 0 
            END as fantasy_points_per_game,
            passing_yards, passing_tds, passing_interceptions,
            rushing_yards, rushing_tds,
            receiving_yards, receiving_tds, receptions,
            field_goals_made, extra_points_made
        FROM nfl_players 
        WHERE position = ? AND season = ? AND games_played > 0
        ORDER BY fantasy_points DESC
        LIMIT ?
    '''
    
    df = pd.read_sql_query(query, conn, params=[position, season, limit])
    return df

def get_top_defenses(season: int = 2024, limit: int = 15) -> pd.DataFrame:
    """Get top team defenses ranked by fantasy points"""
    
    query = '''
        SELECT 
            team_name,
            fantasy_points,
            sacks,
            interceptions,
            fumbles_recovered,
            defensive_tds,
            points_allowed_per_game,
            total_yards_allowed
        FROM nfl_team_defense 
        WHERE season = ?
        ORDER BY fantasy_points DESC
        LIMIT ?
    '''
    
    df = pd.read_sql_query(query, conn, params=[season, limit])
    return df

def get_consistent_players_by_position(position: str, season: int = 2024, min_games: int = 8) -> pd.DataFrame:
    """Get most consistent players (high fantasy points per game with good games played)"""
    
    query = '''
        SELECT 
            player_name,
            team_name,
            position,
            games_played,
            fantasy_points,
            CASE 
                WHEN games_played > 0 THEN fantasy_points / games_played 
                ELSE 0 
            END as fantasy_points_per_game,
            passing_yards, passing_tds, rushing_yards, rushing_tds,
            receiving_yards, receiving_tds, receptions
        FROM nfl_players 
        WHERE position = ? AND season = ? AND games_played >= ?
        ORDER BY fantasy_points_per_game DESC, fantasy_points DESC
        LIMIT 20
    '''
    
    df = pd.read_sql_query(query, conn, params=[position, season, min_games])
    return df

def get_breakout_players(position: str, min_fantasy_points: float = 100.0) -> pd.DataFrame:
    """Compare 2023 vs 2024 performance to identify breakout players"""
    
    query = '''
        SELECT 
            p2024.player_name,
            p2024.team_name,
            p2024.position,
            COALESCE(p2023.fantasy_points, 0) as fantasy_points_2023,
            p2024.fantasy_points as fantasy_points_2024,
            (p2024.fantasy_points - COALESCE(p2023.fantasy_points, 0)) as fantasy_improvement,
            CASE 
                WHEN COALESCE(p2023.fantasy_points, 0) > 0 
                THEN ((p2024.fantasy_points - p2023.fantasy_points) / p2023.fantasy_points) * 100 
                ELSE 100 
            END as pct_improvement
        FROM nfl_players p2024
        LEFT JOIN nfl_players p2023 ON p2024.player_id = p2023.player_id AND p2023.season = 2023
        WHERE p2024.season = 2024 AND p2024.position = ? 
            AND p2024.fantasy_points >= ?
        ORDER BY fantasy_improvement DESC
        LIMIT 20
    '''
    
    df = pd.read_sql_query(query, conn, params=[position, min_fantasy_points])
    return df

def analyze_position_depth(season: int = 2024) -> Dict[str, Dict]:
    """Analyze the depth at each fantasy position"""
    
    analysis = {}
    positions = ['QB', 'RB', 'WR', 'TE', 'PK']
    
    for pos in positions:
        query = '''
            SELECT 
                COUNT(*) as total_players,
                AVG(fantasy_points) as avg_fantasy_points,
                MIN(fantasy_points) as min_fantasy_points,
                MAX(fantasy_points) as max_fantasy_points,
                COUNT(CASE WHEN fantasy_points >= 100 THEN 1 END) as players_over_100,
                COUNT(CASE WHEN games_played >= 10 THEN 1 END) as reliable_players
            FROM nfl_players 
            WHERE position = ? AND season = ? AND games_played > 0
        '''
        
        cursor = conn.cursor()
        cursor.execute(query, [pos, season])
        result = cursor.fetchone()
        
        analysis[pos] = {
            'total_players': result[0],
            'avg_fantasy_points': round(result[1], 2) if result[1] else 0,
            'min_fantasy_points': result[2] if result[2] else 0,
            'max_fantasy_points': result[3] if result[3] else 0,
            'players_over_100': result[4],
            'reliable_players': result[5]
        }
    
    return analysis

def get_value_picks(position: str, season: int = 2024) -> pd.DataFrame:
    """Find value picks - players with high fantasy points per game but might be overlooked"""
    
    query = '''
        SELECT 
            player_name,
            team_name,
            games_played,
            fantasy_points,
            CASE 
                WHEN games_played > 0 THEN fantasy_points / games_played 
                ELSE 0 
            END as fantasy_points_per_game,
            passing_tds + rushing_tds + receiving_tds as total_tds,
            passing_yards + rushing_yards + receiving_yards as total_yards
        FROM nfl_players 
        WHERE position = ? AND season = ? 
            AND games_played >= 6 
            AND fantasy_points >= 50
        ORDER BY fantasy_points_per_game DESC
    '''
    
    df = pd.read_sql_query(query, conn, params=[position, season])
    return df

def print_fantasy_analysis():
    """Print comprehensive fantasy analysis"""
    
    print("=" * 80)
    print("NFL FANTASY FOOTBALL ANALYSIS - 2024 Season")
    print("=" * 80)
    
    # Position depth analysis
    print("\n📊 POSITION DEPTH ANALYSIS")
    print("-" * 40)
    depth_analysis = analyze_position_depth(2024)
    
    for position, stats in depth_analysis.items():
        print(f"\n{position}:")
        print(f"  Total Players: {stats['total_players']}")
        print(f"  Average Fantasy Points: {stats['avg_fantasy_points']}")
        print(f"  Top Performer: {stats['max_fantasy_points']} points")
        print(f"  Players Over 100 Points: {stats['players_over_100']}")
        print(f"  Reliable Players (10+ games): {stats['reliable_players']}")
    
    # Top performers by position
    positions = ['QB', 'RB', 'WR', 'TE', 'PK']
    
    for position in positions:
        print(f"\n🏆 TOP {position}s (2024)")
        print("-" * 40)
        top_players = get_top_players_by_position(position, 2024, 10)
        
        if not top_players.empty:
            for idx, player in top_players.iterrows():
                print(f"{idx+1:2d}. {player['player_name']:<20} ({player['team_name']:<15}) "
                      f"- {player['fantasy_points']:6.1f} pts ({player['fantasy_points_per_game']:4.1f}/game)")
        else:
            print("   No data available")
    
    # Top defenses
    print(f"\n🛡️  TOP DEFENSES (2024)")
    print("-" * 40)
    top_defenses = get_top_defenses(2024, 10)
    
    if not top_defenses.empty:
        for idx, defense in top_defenses.iterrows():
            print(f"{idx+1:2d}. {defense['team_name']:<20} - {defense['fantasy_points']:6.1f} pts "
                  f"({defense['points_allowed_per_game']:4.1f} PA/G)")
    else:
        print("   No data available")
    
    # Breakout players analysis
    print(f"\n📈 BREAKOUT PLAYERS (2023 → 2024)")
    print("-" * 40)
    
    for position in ['QB', 'RB', 'WR', 'TE']:
        breakouts = get_breakout_players(position, 80.0)
        if not breakouts.empty and len(breakouts) > 0:
            print(f"\n{position} Breakouts:")
            for idx, player in breakouts.head(3).iterrows():
                improvement = player['fantasy_improvement']
                pct_change = player['pct_improvement']
                print(f"  • {player['player_name']:<20} (+{improvement:5.1f} pts, +{pct_change:4.1f}%)")
    
    # Value picks
    print(f"\n💰 VALUE PICKS (High Points Per Game)")
    print("-" * 40)
    
    for position in ['RB', 'WR', 'TE']:
        value_picks = get_value_picks(position, 2024)
        if not value_picks.empty:
            print(f"\n{position} Values:")
            # Show players with solid per-game production but maybe lower total due to fewer games
            for idx, player in value_picks.head(3).iterrows():
                if player['games_played'] < 14:  # Players who missed time but were productive
                    print(f"  • {player['player_name']:<20} - {player['fantasy_points_per_game']:4.1f} pts/game "
                          f"({player['games_played']} games)")

def create_draft_rankings():
    """Create overall draft rankings combining all positions"""
    
    print(f"\n🎯 OVERALL DRAFT RANKINGS (2024)")
    print("-" * 60)
    
    query = '''
        SELECT 
            player_name,
            team_name,
            position,
            fantasy_points,
            CASE 
                WHEN games_played > 0 THEN fantasy_points / games_played 
                ELSE 0 
            END as fantasy_points_per_game,
            games_played
        FROM nfl_players 
        WHERE season = 2024 AND games_played > 0
        ORDER BY fantasy_points DESC
        LIMIT 50
    '''
    
    df = pd.read_sql_query(query, conn)
    
    if not df.empty:
        for idx, player in df.iterrows():
            pos_color = {
                'QB': '🎯', 'RB': '🏃', 'WR': '🙌', 'TE': '💪', 'PK': '🦵'
            }.get(player['position'], '⚡')
            
            print(f"{idx+1:2d}. {pos_color} {player['player_name']:<22} {player['position']:<3} "
                  f"({player['team_name']:<12}) - {player['fantasy_points']:6.1f} pts")
    else:
        print("   No data available")

def check_available_seasons():
    """Check what seasons have data in the database"""
    query = "SELECT DISTINCT season FROM nfl_players ORDER BY season"
    df = pd.read_sql_query(query, conn)
    player_seasons = df['season'].tolist() if not df.empty else []
    
    query = "SELECT DISTINCT season FROM nfl_team_defense ORDER BY season"  
    df = pd.read_sql_query(query, conn)
    defense_seasons = df['season'].tolist() if not df.empty else []
    
    return player_seasons, defense_seasons

def print_multi_season_comparison(seasons: List[int]):
    """Show comparison across available seasons"""
    if len(seasons) < 2:
        return
        
    print(f"\n📊 MULTI-SEASON COMPARISON ({seasons[0]} vs {seasons[1]})")
    print("-" * 50)
    
    for season in seasons:
        query = f'''
            SELECT 
                position,
                COUNT(*) as player_count,
                AVG(fantasy_points) as avg_points,
                MAX(fantasy_points) as max_points
            FROM nfl_players 
            WHERE season = {season} AND games_played > 0
            GROUP BY position
            ORDER BY position
        '''
        
        df = pd.read_sql_query(query, conn)
        if not df.empty:
            print(f"\n{season} Season:")
            for _, row in df.iterrows():
                print(f"  {row['position']}: {row['player_count']} players, "
                      f"avg {row['avg_points']:.1f} pts, top {row['max_points']:.1f} pts")

if __name__ == "__main__":
    try:
        # Check what data we have available
        player_seasons, defense_seasons = check_available_seasons()
        
        print("=" * 80)
        print("NFL FANTASY FOOTBALL ANALYSIS")
        print("=" * 80)
        
        if player_seasons:
            seasons_text = ", ".join(map(str, player_seasons))
            print(f"📅 Data available for seasons: {seasons_text}")
            primary_season = max(player_seasons)  # Use most recent season
            print(f"🎯 Primary analysis using {primary_season} season data")
            
            # Show multi-season comparison if we have multiple years
            if len(player_seasons) > 1:
                print_multi_season_comparison(player_seasons)
        else:
            print("❌ No player data found. Run 'python build_nfl_database.py' first.")
            exit(1)
            
        print("=" * 80)
        
        # Position depth analysis
        print(f"\n📊 POSITION DEPTH ANALYSIS ({primary_season})")
        print("-" * 40)
        depth_analysis = analyze_position_depth(primary_season)
        
        for position, stats in depth_analysis.items():
            print(f"\n{position}:")
            print(f"  Total Players: {stats['total_players']}")
            print(f"  Average Fantasy Points: {stats['avg_fantasy_points']}")
            print(f"  Top Performer: {stats['max_fantasy_points']} points")
            print(f"  Players Over 100 Points: {stats['players_over_100']}")
            print(f"  Reliable Players (10+ games): {stats['reliable_players']}")
        
        # Top performers by position
        positions = ['QB', 'RB', 'WR', 'TE', 'PK']
        
        for position in positions:
            print(f"\n🏆 TOP {position}s ({primary_season})")
            print("-" * 40)
            top_players = get_top_players_by_position(position, primary_season, 10)
            
            if not top_players.empty:
                for idx, player in top_players.iterrows():
                    print(f"{idx+1:2d}. {player['player_name']:<20} ({player['team_name']:<15}) "
                          f"- {player['fantasy_points']:6.1f} pts ({player['fantasy_points_per_game']:4.1f}/game)")
            else:
                print("   No data available")
        
        # Top defenses
        print(f"\n🛡️  TOP DEFENSES ({primary_season})")
        print("-" * 40)
        top_defenses = get_top_defenses(primary_season, 10)
        
        if not top_defenses.empty:
            for idx, defense in top_defenses.iterrows():
                print(f"{idx+1:2d}. {defense['team_name']:<20} - {defense['fantasy_points']:6.1f} pts "
                      f"({defense['points_allowed_per_game']:4.1f} PA/G)")
        else:
            print("   No data available")
            
        print(f"\n🎯 OVERALL DRAFT RANKINGS ({primary_season})")
        print("-" * 60)
        
        query = f'''
            SELECT 
                player_name,
                team_name,
                position,
                fantasy_points,
                CASE 
                    WHEN games_played > 0 THEN fantasy_points / games_played 
                    ELSE 0 
                END as fantasy_points_per_game,
                games_played
            FROM nfl_players 
            WHERE season = {primary_season} AND games_played > 0
            ORDER BY fantasy_points DESC
            LIMIT 30
        '''
        
        df = pd.read_sql_query(query, conn)
        
        if not df.empty:
            for idx, player in df.iterrows():
                pos_color = {
                    'QB': '🎯', 'RB': '🏃', 'WR': '🙌', 'TE': '💪', 'PK': '🦵'
                }.get(player['position'], '⚡')
                
                print(f"{idx+1:2d}. {pos_color} {player['player_name']:<22} {player['position']:<3} "
                      f"({player['team_name']:<12}) - {player['fantasy_points']:6.1f} pts")
        else:
            print("   No data available")
        
    except sqlite3.OperationalError as e:
        print("Error: Could not access NFL database.")
        print("Make sure to run 'build_nfl_database.py' first to create the database.")
        print(f"Technical error: {e}")
        
    finally:
        conn.close()