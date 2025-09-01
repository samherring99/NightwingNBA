import requests
import sqlite3
import time

# Quick test with just a few teams and players
conn = sqlite3.connect('nfl_test.db')
cursor = conn.cursor()

def create_test_database():
    """Create NFL database tables"""
    
    # Players table with fantasy-relevant stats
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS nfl_players (
            player_id INTEGER,
            player_name TEXT,
            position TEXT,
            team_id INTEGER,
            team_name TEXT,
            season INTEGER,
            games_played INTEGER,
            
            -- Passing stats (QB)
            passing_yards FLOAT,
            passing_tds INTEGER,
            passing_interceptions INTEGER,
            passing_completions INTEGER,
            passing_attempts INTEGER,
            passing_completion_pct FLOAT,
            qb_rating FLOAT,
            qbr FLOAT,
            
            -- Rushing stats (RB, QB)
            rushing_yards FLOAT,
            rushing_tds INTEGER,
            rushing_attempts INTEGER,
            rushing_avg FLOAT,
            rushing_long INTEGER,
            
            -- Receiving stats (WR, TE, RB)
            receiving_yards FLOAT,
            receiving_tds INTEGER,
            receptions INTEGER,
            targets INTEGER,
            receiving_avg FLOAT,
            receiving_long INTEGER,
            
            -- Kicking stats (K)
            field_goals_made INTEGER,
            field_goals_attempted INTEGER,
            field_goal_pct FLOAT,
            extra_points_made INTEGER,
            extra_points_attempted INTEGER,
            
            -- General stats
            fumbles INTEGER,
            fumbles_lost INTEGER,
            total_touchdowns INTEGER,
            fantasy_points FLOAT,
            
            PRIMARY KEY (player_id, season)
        )
    ''')
    
    # Team defense table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS nfl_team_defense (
            team_id INTEGER,
            team_name TEXT,
            season INTEGER,
            
            -- Defensive stats
            sacks FLOAT,
            interceptions INTEGER,
            fumbles_recovered INTEGER,
            fumbles_forced INTEGER,
            defensive_tds INTEGER,
            safeties INTEGER,
            
            -- Points allowed
            points_allowed FLOAT,
            points_allowed_per_game FLOAT,
            
            -- Yards allowed
            total_yards_allowed FLOAT,
            passing_yards_allowed FLOAT,
            rushing_yards_allowed FLOAT,
            
            -- Fantasy points
            fantasy_points FLOAT,
            
            PRIMARY KEY (team_id, season)
        )
    ''')

def add_test_data():
    """Add some sample test data to verify our analysis scripts work"""
    
    # Sample QB data (35 columns total)
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (1, 'Josh Allen', 'QB', 2, 'Buffalo Bills', 2024, 17, 
         4306, 29, 18, 359, 560, 64.1, 92.2, 62.5,
         524, 15, 90, 5.8, 76, 0, 0, 0, 0, 0.0, 0,
         0, 0, 0.0, 0, 0, 6, 1, 44, 420.5)
    ''')
    
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (2, 'Lamar Jackson', 'QB', 33, 'Baltimore Ravens', 2024, 16,
         3678, 24, 7, 307, 457, 67.2, 112.7, 65.8,
         821, 5, 4.8, 49, 0, 0, 0, 0, 0, 0,
         0, 0, 0.0, 0, 0, 4, 2, 29, 415.2)
    ''')
    
    # Sample RB data  
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (3, 'Christian McCaffrey', 'RB', 25, 'San Francisco 49ers', 2024, 16,
         0, 0, 0, 0, 0, 0.0, 0.0, 0.0,
         1459, 14, 272, 5.4, 72, 564, 7, 67, 81, 8.4, 44,
         0, 0, 0.0, 0, 0, 3, 1, 21, 358.3)
    ''')
    
    # Sample WR data
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (4, 'Tyreek Hill', 'WR', 15, 'Miami Dolphins', 2024, 17,
         0, 0, 0, 0, 0, 0.0, 0.0, 0.0,
         0, 0, 0, 0.0, 0, 1799, 13, 119, 171, 15.1, 83,
         0, 0, 0.0, 0, 0, 2, 0, 13, 311.9)
    ''')
    
    # Sample TE data
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (5, 'Travis Kelce', 'TE', 12, 'Kansas City Chiefs', 2024, 16,
         0, 0, 0, 0, 0, 0.0, 0.0, 0.0,
         0, 0, 0, 0.0, 0, 984, 5, 93, 121, 10.6, 38,
         0, 0, 0.0, 0, 0, 1, 0, 5, 191.4)
    ''')
    
    # Sample K data
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_players VALUES 
        (6, 'Justin Tucker', 'K', 33, 'Baltimore Ravens', 2024, 17,
         0, 0, 0, 0, 0, 0.0, 0.0, 0.0,
         0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0.0, 0,
         30, 37, 81.1, 34, 34, 0, 0, 0, 124.0)
    ''')
    
    # Sample team defense
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_team_defense VALUES 
        (33, 'Baltimore Ravens', 2024, 60, 31, 13, 28, 4, 1, 
         281, 16.5, 4949, 3070, 1879, 195.2)
    ''')
    
    cursor.execute('''
        INSERT OR REPLACE INTO nfl_team_defense VALUES 
        (8, 'Denver Broncos', 2024, 63, 29, 16, 31, 3, 0,
         313, 18.4, 4591, 2556, 2035, 178.5)
    ''')

if __name__ == "__main__":
    print("Creating test NFL database...")
    create_test_database()
    add_test_data()
    conn.commit()
    conn.close()
    print("Test database created: nfl_test.db")