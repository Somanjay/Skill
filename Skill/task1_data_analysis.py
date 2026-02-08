"""
Task 1: CSV Data Analysis with Pandas and Matplotlib
Author: SNEHIL SOMANJAY
Date: January 2026

Analysis of IMDB Top 1000 Movies dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# using seaborn style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data(filepath):
    print("=" * 80)
    print("Loading Data...")
    print("=" * 80)
    
    df = pd.read_csv(filepath)
    
    print("\nDataset Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDataset Info:")
    print(df.info())
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    return df

def calculate_averages(df):
    # calculating different averages from the dataset
    print("\n" + "=" * 80)
    print("CALCULATING AVERAGES")
    print("=" * 80)
    
    avg_rating = df['IMDB_Rating'].mean()
    print(f"\nAverage IMDB Rating: {avg_rating:.2f}")
    
    avg_runtime = df['Runtime'].mean()
    print(f"Average Runtime: {avg_runtime:.2f} minutes")
    
    avg_votes = df['No_of_Votes'].mean()
    print(f"Average Number of Votes: {avg_votes:,.0f}")
    
    avg_gross = df['Gross'].mean()
    print(f"Average Gross Revenue: ${avg_gross:,.2f}")
    
    avg_metascore = df['Metascore'].mean()
    print(f"Average Metascore: {avg_metascore:.2f}")
    
    return {
        'rating': avg_rating,
        'runtime': avg_runtime,
        'votes': avg_votes,
        'gross': avg_gross,
        'metascore': avg_metascore
    }

def create_bar_chart(df):
    # bar chart for top 10 movies
    print("\n" + "=" * 80)
    print("Creating Bar Chart...")
    print("=" * 80)
    
    top_movies = df.nlargest(10, 'IMDB_Rating')[['Series_Title', 'IMDB_Rating']]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(top_movies)), top_movies['IMDB_Rating'], color='steelblue', edgecolor='black')
    
    plt.xlabel('Movies', fontsize=12, fontweight='bold')
    plt.ylabel('IMDB Rating', fontsize=12, fontweight='bold')
    plt.title('Top 10 Movies by IMDB Rating', fontsize=14, fontweight='bold')
    plt.xticks(range(len(top_movies)), top_movies['Series_Title'], rotation=45, ha='right')
    plt.ylim(8.5, 9.5)
    plt.grid(axis='y', alpha=0.3)
    
    # adding labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('bar_chart_top_movies.png', dpi=300, bbox_inches='tight')
    print("Bar chart saved!")
    plt.show()

def create_scatter_plot(df):
    print("\n" + "=" * 80)
    print("Creating Scatter Plot...")
    print("=" * 80)
    
    plt.figure(figsize=(12, 7))
    
    scatter = plt.scatter(df['Runtime'], df['IMDB_Rating'], 
                         c=df['IMDB_Rating'], cmap='viridis', 
                         s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    plt.xlabel('Runtime (minutes)', fontsize=12, fontweight='bold')
    plt.ylabel('IMDB Rating', fontsize=12, fontweight='bold')
    plt.title('Runtime vs IMDB Rating', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, label='IMDB Rating')
    plt.grid(True, alpha=0.3)
    
    # trend line
    z = np.polyfit(df['Runtime'], df['IMDB_Rating'], 1)
    p = np.poly1d(z)
    plt.plot(df['Runtime'], p(df['Runtime']), "r--", alpha=0.8, linewidth=2, label='Trend')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('scatter_plot_runtime_rating.png', dpi=300, bbox_inches='tight')
    print("Scatter plot saved!")
    plt.show()

def create_heatmap(df):
    print("\n" + "=" * 80)
    print("Creating Correlation Heatmap...")
    print("=" * 80)
    
    # selecting numeric columns
    numeric_cols = ['IMDB_Rating', 'Runtime', 'No_of_Votes', 'Gross', 'Metascore']
    correlation_data = df[numeric_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_data, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('heatmap_correlation.png', dpi=300, bbox_inches='tight')
    print("Heatmap saved!")
    plt.show()

def additional_visualizations(df):
    print("\n" + "=" * 80)
    print("Creating Additional Visualizations...")
    print("=" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Top Genres
    genre_counts = df['Genre'].value_counts().head(10)
    axes[0, 0].barh(range(len(genre_counts)), genre_counts.values, color='coral')
    axes[0, 0].set_yticks(range(len(genre_counts)))
    axes[0, 0].set_yticklabels(genre_counts.index)
    axes[0, 0].set_xlabel('Number of Movies', fontweight='bold')
    axes[0, 0].set_title('Top 10 Genres', fontweight='bold')
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # Movies by Decade
    df['Decade'] = (df['Released_Year'] // 10) * 10
    decade_counts = df['Decade'].value_counts().sort_index()
    axes[0, 1].plot(decade_counts.index, decade_counts.values, marker='o', 
                   linewidth=2, markersize=8, color='green')
    axes[0, 1].set_xlabel('Decade', fontweight='bold')
    axes[0, 1].set_ylabel('Number of Movies', fontweight='bold')
    axes[0, 1].set_title('Movies by Decade', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Rating Distribution
    axes[1, 0].hist(df['IMDB_Rating'], bins=20, color='skyblue', edgecolor='black')
    axes[1, 0].set_xlabel('IMDB Rating', fontweight='bold')
    axes[1, 0].set_ylabel('Frequency', fontweight='bold')
    axes[1, 0].set_title('Rating Distribution', fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Revenue vs Rating
    df_gross = df.dropna(subset=['Gross'])
    axes[1, 1].scatter(df_gross['IMDB_Rating'], df_gross['Gross']/1e6, 
                      alpha=0.5, color='purple', s=50)
    axes[1, 1].set_xlabel('IMDB Rating', fontweight='bold')
    axes[1, 1].set_ylabel('Gross Revenue (Million $)', fontweight='bold')
    axes[1, 1].set_title('Rating vs Revenue', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('additional_visualizations.png', dpi=300, bbox_inches='tight')
    print("Additional visualizations saved!")
    plt.show()

def show_insights(df, averages):
    print("\n" + "=" * 80)
    print("KEY INSIGHTS")
    print("=" * 80)
    
    print("\nAnalysis Results:\n")
    
    # Rating Analysis
    print("1. RATINGS:")
    print(f"   - Average IMDB rating is {averages['rating']:.2f}")
    highest_rated = df.nlargest(1, 'IMDB_Rating').iloc[0]
    print(f"   - Highest rated: '{highest_rated['Series_Title']}' ({highest_rated['IMDB_Rating']})")
    
    # Runtime
    print("\n2. RUNTIME:")
    print(f"   - Average runtime: {averages['runtime']:.0f} minutes ({averages['runtime']/60:.1f} hours)")
    longest = df.nlargest(1, 'Runtime').iloc[0]
    print(f"   - Longest movie: '{longest['Series_Title']}' ({longest['Runtime']} minutes)")
    
    # Popularity
    print("\n3. POPULARITY:")
    print(f"   - Average votes: {averages['votes']:,.0f}")
    most_voted = df.nlargest(1, 'No_of_Votes').iloc[0]
    print(f"   - Most voted: '{most_voted['Series_Title']}' ({most_voted['No_of_Votes']:,} votes)")
    
    # Genre
    print("\n4. GENRES:")
    top_genre = df['Genre'].value_counts().index[0]
    genre_count = df['Genre'].value_counts().iloc[0]
    print(f"   - Most common: {top_genre} ({genre_count} movies)")
    
    # Correlation findings
    print("\n5. CORRELATIONS:")
    numeric_cols = ['IMDB_Rating', 'Runtime', 'No_of_Votes', 'Gross', 'Metascore']
    corr_matrix = df[numeric_cols].corr()
    rating_corr = corr_matrix['IMDB_Rating'].drop('IMDB_Rating').sort_values(ascending=False)
    print(f"   - Strongest correlation with rating: {rating_corr.index[0]} ({rating_corr.iloc[0]:.3f})")
    
    # Revenue
    print("\n6. REVENUE:")
    df_gross = df.dropna(subset=['Gross'])
    print(f"   - Average gross: ${averages['gross']:,.2f}")
    highest_gross = df_gross.nlargest(1, 'Gross').iloc[0]
    print(f"   - Highest grossing: '{highest_gross['Series_Title']}' (${highest_gross['Gross']:,.2f})")
    
    # Timeline
    print("\n7. TIMELINE:")
    df['Decade'] = (df['Released_Year'] // 10) * 10
    popular_decade = df['Decade'].value_counts().index[0]
    print(f"   - Most movies from: {popular_decade}s")
    print(f"   - Dataset spans: {df['Released_Year'].min()} to {df['Released_Year'].max()}")
    
    print("\n" + "=" * 80)
    print("Summary: The dataset shows highly rated movies across different decades,")
    print("with clear patterns in genres and correlations between various features.")
    print("=" * 80)

# main execution
if __name__ == "__main__":
    csv_file = 'imdb-top-1000.csv'
    
    try:
        # load data
        df = load_data(csv_file)
        
        # calculate stats
        averages = calculate_averages(df)
        
        # create visualizations
        create_bar_chart(df)
        create_scatter_plot(df)
        create_heatmap(df)
        additional_visualizations(df)
        
        # show insights
        show_insights(df, averages)
        
        print("\nAnalysis completed!")
        print("Check the current folder for PNG files.")
        
    except FileNotFoundError:
        print(f"Error: '{csv_file}' not found!")
        print("Make sure the CSV file is in the same folder.")
    except Exception as e:
        print(f"Something went wrong: {str(e)}")
