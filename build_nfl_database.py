import requests
import sqlite3
import time
import json
from datetime import datetime

# Database connection
conn = sqlite3.connect('nfl_datastore.db', detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES)
cursor = conn.cursor()

# NFL API endpoints
BASE_URL = "http://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
SEASONS = [2023, 2024]

def create_nfl_database(cursor):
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
    
    print("NFL database tables created successfully")

def get_all_nfl_teams(season):
    """Fetch all NFL team IDs for a given season"""
    teams = []
    
    # Get first page
    url = f"{BASE_URL}/seasons/{season}/teams"
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Error fetching teams: {response.status_code}")
        return teams
        
    data = response.json()
    page_count = data.get('pageCount', 1)
    
    # Extract team IDs from all pages
    for page in range(1, page_count + 1):
        if page > 1:
            response = requests.get(url, params={"page": page})
            data = response.json()
            
        for item in data.get('items', []):
            team_ref = item.get('$ref', '')
            team_id = team_ref.split('/')[-1].split('?')[0]
            teams.append(int(team_id))
            
        time.sleep(0.1)  # Rate limiting
    
    print(f"Found {len(teams)} teams for season {season}")
    return teams

def get_team_info(team_id, season):
    """Get basic team information"""
    url = f"{BASE_URL}/seasons/{season}/teams/{team_id}"
    response = requests.get(url)
    if response.status_code != 200:
        return None
        
    data = response.json()
    return {
        'id': data.get('id'),
        'name': data.get('displayName', ''),
        'abbreviation': data.get('abbreviation', '')
    }

def get_team_players(team_id, season):
    """Fetch all players for a team in a season"""
    players = []
    url = f"{BASE_URL}/seasons/{season}/teams/{team_id}/athletes"
    
    # Get first page
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Error fetching players for team {team_id}: {response.status_code}")
        return players
        
    data = response.json()
    page_count = data.get('pageCount', 1)
    
    # Extract player IDs from all pages
    for page in range(1, page_count + 1):
        if page > 1:
            response = requests.get(url, params={"page": page})
            data = response.json()
            
        for item in data.get('items', []):
            player_ref = item.get('$ref', '')
            player_id = player_ref.split('/')[-1].split('?')[0]
            players.append(int(player_id))
            
        time.sleep(0.1)  # Rate limiting
    
    return players

def get_player_info(player_id, season):
    """Get basic player information"""
    url = f"{BASE_URL}/seasons/{season}/athletes/{player_id}"
    response = requests.get(url)
    if response.status_code != 200:
        return None
        
    data = response.json()
    position = data.get('position', {})
    
    return {
        'id': data.get('id'),
        'name': data.get('displayName', ''),
        'position': position.get('abbreviation', '') if position else 'UNK'
    }

def get_player_stats(player_id, season):
    """Get player statistics for regular season"""
    url = f"{BASE_URL}/seasons/{season}/types/2/athletes/{player_id}/statistics/0"
    response = requests.get(url)
    if response.status_code != 200:
        print(f"No stats found for player {player_id} in season {season}")
        return None
        
    data = response.json()
    splits = data.get('splits', {})
    categories = splits.get('categories', [])
    
    # Initialize stats dict
    stats = {
        'games_played': 0,
        'passing_yards': 0, 'passing_tds': 0, 'passing_interceptions': 0,
        'passing_completions': 0, 'passing_attempts': 0, 'passing_completion_pct': 0,
        'qb_rating': 0, 'qbr': 0,
        'rushing_yards': 0, 'rushing_tds': 0, 'rushing_attempts': 0, 'rushing_avg': 0, 'rushing_long': 0,
        'receiving_yards': 0, 'receiving_tds': 0, 'receptions': 0, 'targets': 0, 'receiving_avg': 0, 'receiving_long': 0,
        'field_goals_made': 0, 'field_goals_attempted': 0, 'field_goal_pct': 0,
        'extra_points_made': 0, 'extra_points_attempted': 0,
        'fumbles': 0, 'fumbles_lost': 0, 'total_touchdowns': 0
    }
    
    # Parse stats from categories
    for category in categories:
        cat_name = category.get('name', '')
        cat_stats = category.get('stats', [])
        
        for stat in cat_stats:
            stat_name = stat.get('name', '')
            value = stat.get('value', 0)
            
            # Map API stat names to our database columns
            if stat_name == 'gamesPlayed':
                stats['games_played'] = value
            elif stat_name == 'passingYards':
                stats['passing_yards'] = value
            elif stat_name == 'passingTouchdowns':
                stats['passing_tds'] = value
            elif stat_name == 'interceptions':
                stats['passing_interceptions'] = value
            elif stat_name == 'completions':
                stats['passing_completions'] = value
            elif stat_name == 'passingAttempts':
                stats['passing_attempts'] = value
            elif stat_name == 'completionPct':
                stats['passing_completion_pct'] = value
            elif stat_name == 'QBRating':
                stats['qb_rating'] = value
            elif stat_name == 'QBR':
                stats['qbr'] = value
            elif stat_name == 'rushingYards':
                stats['rushing_yards'] = value
            elif stat_name == 'rushingTouchdowns':
                stats['rushing_tds'] = value
            elif stat_name == 'rushingAttempts':
                stats['rushing_attempts'] = value
            elif stat_name == 'rushingYardsPerAttempt':
                stats['rushing_avg'] = value
            elif stat_name == 'longRushing':
                stats['rushing_long'] = value
            elif stat_name == 'receivingYards':
                stats['receiving_yards'] = value
            elif stat_name == 'receivingTouchdowns':
                stats['receiving_tds'] = value
            elif stat_name == 'receptions':
                stats['receptions'] = value
            elif stat_name == 'receivingTargets':
                stats['targets'] = value
            elif stat_name == 'receivingYardsPerReception':
                stats['receiving_avg'] = value
            elif stat_name == 'longReception':
                stats['receiving_long'] = value
            elif stat_name == 'fieldGoalsMade':
                stats['field_goals_made'] = value
            elif stat_name == 'fieldGoalsAttempted':
                stats['field_goals_attempted'] = value
            elif stat_name == 'fieldGoalPct':
                stats['field_goal_pct'] = value
            elif stat_name == 'extraPointsMade':
                stats['extra_points_made'] = value
            elif stat_name == 'extraPointsAttempted':
                stats['extra_points_attempted'] = value
            elif stat_name == 'fumbles':
                stats['fumbles'] = value
            elif stat_name == 'fumblesLost':
                stats['fumbles_lost'] = value
            elif stat_name == 'totalTouchdowns':
                stats['total_touchdowns'] = value
    
    return stats

def get_team_defense_stats(team_id, season):
    """Get team defensive statistics"""
    url = f"{BASE_URL}/seasons/{season}/types/2/teams/{team_id}/statistics"
    response = requests.get(url)
    if response.status_code != 200:
        print(f"No defensive stats found for team {team_id} in season {season}")
        return None
        
    data = response.json()
    splits = data.get('splits', {})
    categories = splits.get('categories', [])
    
    # Initialize defensive stats
    def_stats = {
        'sacks': 0, 'interceptions': 0, 'fumbles_recovered': 0, 'fumbles_forced': 0,
        'defensive_tds': 0, 'safeties': 0, 'points_allowed': 0, 'points_allowed_per_game': 0,
        'total_yards_allowed': 0, 'passing_yards_allowed': 0, 'rushing_yards_allowed': 0
    }
    
    # Parse defensive stats
    for category in categories:
        cat_stats = category.get('stats', [])
        
        for stat in cat_stats:
            stat_name = stat.get('name', '')
            value = stat.get('value', 0)
            
            if stat_name == 'sacks':
                def_stats['sacks'] = value
            elif stat_name == 'interceptions':
                def_stats['interceptions'] = value
            elif stat_name == 'fumblesRecovered':
                def_stats['fumbles_recovered'] = value
            elif stat_name == 'fumblesForced':
                def_stats['fumbles_forced'] = value
            elif stat_name == 'defensiveTouchdowns':
                def_stats['defensive_tds'] = value
            elif stat_name == 'safeties':
                def_stats['safeties'] = value
            elif stat_name == 'pointsAllowed':
                def_stats['points_allowed'] = value
            elif stat_name == 'pointsAllowedPerGame':
                def_stats['points_allowed_per_game'] = value
            elif stat_name == 'totalYardsAllowed':
                def_stats['total_yards_allowed'] = value
            elif stat_name == 'passingYardsAllowed':
                def_stats['passing_yards_allowed'] = value
            elif stat_name == 'rushingYardsAllowed':
                def_stats['rushing_yards_allowed'] = value
    
    return def_stats

def calculate_fantasy_points(stats, position):
    """Calculate fantasy points based on standard scoring"""
    points = 0
    
    if position == 'QB':
        # QB scoring: 1pt per 25 pass yds, 6pts per pass TD, -2pts per INT, 1pt per 10 rush yds, 6pts per rush TD
        points += (stats.get('passing_yards', 0) / 25.0)
        points += (stats.get('passing_tds', 0) * 6)
        points -= (stats.get('passing_interceptions', 0) * 2)
        points += (stats.get('rushing_yards', 0) / 10.0)
        points += (stats.get('rushing_tds', 0) * 6)
        points -= (stats.get('fumbles_lost', 0) * 2)
        
    elif position == 'RB':
        # RB scoring: 1pt per 10 rush yds, 6pts per rush TD, 1pt per rec, 1pt per 10 rec yds, 6pts per rec TD
        points += (stats.get('rushing_yards', 0) / 10.0)
        points += (stats.get('rushing_tds', 0) * 6)
        points += (stats.get('receptions', 0) * 1)
        points += (stats.get('receiving_yards', 0) / 10.0)
        points += (stats.get('receiving_tds', 0) * 6)
        points -= (stats.get('fumbles_lost', 0) * 2)
        
    elif position in ['WR', 'TE']:
        # WR/TE scoring: 1pt per rec, 1pt per 10 rec yds, 6pts per rec TD
        points += (stats.get('receptions', 0) * 1)
        points += (stats.get('receiving_yards', 0) / 10.0)
        points += (stats.get('receiving_tds', 0) * 6)
        points -= (stats.get('fumbles_lost', 0) * 2)
        
    elif position == 'K':
        # K scoring: 3pts per FG, 1pt per XP
        points += (stats.get('field_goals_made', 0) * 3)
        points += (stats.get('extra_points_made', 0) * 1)
    
    return round(points, 2)

def calculate_defense_fantasy_points(def_stats):
    """Calculate defensive fantasy points"""
    points = 0
    
    # Standard defensive scoring
    points += (def_stats.get('sacks', 0) * 1)
    points += (def_stats.get('interceptions', 0) * 2)
    points += (def_stats.get('fumbles_recovered', 0) * 2)
    points += (def_stats.get('defensive_tds', 0) * 6)
    points += (def_stats.get('safeties', 0) * 2)
    
    # Points allowed scoring (varies by league)
    points_allowed = def_stats.get('points_allowed_per_game', 0)
    if points_allowed == 0:
        points += 10
    elif points_allowed <= 6:
        points += 7
    elif points_allowed <= 13:
        points += 4
    elif points_allowed <= 20:
        points += 1
    elif points_allowed <= 27:
        points += 0
    elif points_allowed <= 34:
        points -= 1
    else:
        points -= 4
    
    return round(points, 2)

def build_nfl_database():
    """Main function to build the NFL database"""
    print("Creating NFL database...")
    create_nfl_database(cursor)
    
    for season in SEASONS:
        print(f"\nProcessing season {season}...")
        
        # Get all teams for this season
        teams = get_all_nfl_teams(season)
        
        for team_id in teams:
            print(f"Processing team {team_id}...")
            
            # Get team info
            team_info = get_team_info(team_id, season)
            if not team_info:
                continue
                
            team_name = team_info['name']
            
            # Get team defensive stats
            def_stats = get_team_defense_stats(team_id, season)
            if def_stats:
                def_stats['fantasy_points'] = calculate_defense_fantasy_points(def_stats)
                
                # Insert team defense data
                cursor.execute('''
                    INSERT OR REPLACE INTO nfl_team_defense VALUES 
                    (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    team_id, team_name, season,
                    def_stats['sacks'], def_stats['interceptions'], def_stats['fumbles_recovered'],
                    def_stats['fumbles_forced'], def_stats['defensive_tds'], def_stats['safeties'],
                    def_stats['points_allowed'], def_stats['points_allowed_per_game'],
                    def_stats['total_yards_allowed'], def_stats['passing_yards_allowed'], 
                    def_stats['rushing_yards_allowed'], def_stats['fantasy_points']
                ))
            
            # Get players for this team
            players = get_team_players(team_id, season)
            
            for player_id in players:
                print(f"  Processing player {player_id}...")
                
                # Get player info
                player_info = get_player_info(player_id, season)
                if not player_info:
                    continue
                    
                player_name = player_info['name']
                position = player_info['position']
                
                # Skip non-fantasy relevant positions
                if position not in ['QB', 'RB', 'WR', 'TE', 'K']:
                    continue
                
                # Get player stats
                stats = get_player_stats(player_id, season)
                if not stats:
                    continue
                
                # Calculate fantasy points
                fantasy_points = calculate_fantasy_points(stats, position)
                
                # Insert player data (35 columns total)
                cursor.execute('''
                    INSERT OR REPLACE INTO nfl_players VALUES 
                    (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    player_id, player_name, position, team_id, team_name, season,
                    stats['games_played'], stats['passing_yards'], stats['passing_tds'], 
                    stats['passing_interceptions'], stats['passing_completions'], stats['passing_attempts'],
                    stats['passing_completion_pct'], stats['qb_rating'], stats['qbr'],
                    stats['rushing_yards'], stats['rushing_tds'], stats['rushing_attempts'], 
                    stats['rushing_avg'], stats['rushing_long'], stats['receiving_yards'], 
                    stats['receiving_tds'], stats['receptions'], stats['targets'], 
                    stats['receiving_avg'], stats['receiving_long'], stats['field_goals_made'], 
                    stats['field_goals_attempted'], stats['field_goal_pct'], stats['extra_points_made'], 
                    stats['extra_points_attempted'], stats['fumbles'], stats['fumbles_lost'], 
                    stats['total_touchdowns'], fantasy_points
                ))
                
                time.sleep(0.1)  # Rate limiting
            
            # Commit after each team to avoid losing data
            conn.commit()
    
    print("\nNFL database build completed!")
    print(f"Database saved as: nfl_datastore.db")

if __name__ == "__main__":
    build_nfl_database()
    conn.close()