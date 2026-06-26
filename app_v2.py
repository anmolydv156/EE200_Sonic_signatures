#==================================================
# IMPORTS
# =================================================
import pickle
import time

import librosa
import librosa.display

import numpy as np
import pandas as pd

import streamlit as st
import tempfile
import matplotlib.pyplot as plt

from collections import Counter
from scipy.ndimage import maximum_filter

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Audio Fingerprinting System",
    page_icon="🎵",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    /* Main page padding */
    .main .block-container{
        padding-top:2rem;
        padding-bottom:2rem;
        padding-left:3rem;
        padding-right:3rem;
    }

    /* Rounded buttons */
    .stButton>button{
        width:100%;
        border-radius:12px;
        height:3rem;
        font-size:18px;
        font-weight:600;
    }

    /* Rounded file uploader */
    .stFileUploader{
        border-radius:15px;
    }

    /* Better metrics */
    div[data-testid="metric-container"]{
        border-radius:15px;
        padding:18px;
        border:1px solid #e5e5e5;
    }

    /* Tabs */
    button[data-baseweb="tab"]{
        font-size:16px;
        font-weight:600;
    }
    
    /* ==========================
    Premium Information Card
    ========================== */

    .info-card{

        background: linear-gradient(135deg,#ffffff,#f8fafc);

        border-radius:18px;

        padding:20px;

        margin-bottom:18px;

        border:1px solid #e5e7eb;

        box-shadow:0 4px 12px rgba(0,0,0,0.08);
    }

    .result-card{

        background:linear-gradient(135deg,#4F46E5,#6366F1);

        color:white;

        border-radius:18px;

        padding:14px;

        text-align:center;

        box-shadow:0 5px 12px rgba(0,0,0,0.18);

        margin-bottom:10px;
    }

    .result-title{

        font-size:15px;

        opacity:0.9;
    }

    .result-value{

        font-size:28px;

        font-weight:700;
    }

    .info-title{

        font-size:24px;

        font-weight:700;

        color:#4F46E5;

        margin-bottom:15px;
    }

    .info-row{

        display:flex;

        justify-content:space-between;

        padding:8px 0;

        border-bottom:1px solid #eeeeee;
    }

    .info-row:last-child{

        border-bottom:none;
    }

    .info-label{

        font-weight:600;

        color:#555555;
    }

    .info-value{

        font-weight:700;

        color:#111827;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# PARAMETERS
# ==================================================

SR = 22050

PEAK_NEIGHBORHOOD_SIZE = 15

PEAK_PERCENTILE = 97

FAN_VALUE = 5

# ==================================================
# PEAK DETECTION
# ==================================================

def find_peaks(audio_path):

    y, sr = librosa.load(
        audio_path,
        sr=SR,
        duration=20
    )

    spectrogram = np.abs(
        librosa.stft(y)
    )

    local_max = (
        spectrogram ==
        maximum_filter(
            spectrogram,
            size=PEAK_NEIGHBORHOOD_SIZE
        )
    )

    threshold = np.percentile(
        spectrogram,
        PEAK_PERCENTILE
    )

    peaks = (
        local_max &
        (spectrogram > threshold)
    )

    freq_idx, time_idx = np.where(
        peaks
    )
    return (
        freq_idx,
        time_idx,
        spectrogram
    )

# ==================================================
# FINGERPRINT GENERATION
# ==================================================

def generate_fingerprints(
    freq_idx,
    time_idx
):

    fingerprints = []

    total_peaks = len(
        freq_idx
    )

    for i in range(
        total_peaks
    ):

        f1 = int(
            freq_idx[i]
        )

        t1 = int(
            time_idx[i]
        )

        for j in range(
            1,
            FAN_VALUE + 1
        ):

            if i + j >= total_peaks:

                break

            f2 = int(
                freq_idx[i + j]
            )

            t2 = int(
                time_idx[i + j]
            )

            dt = t2 - t1

            if dt > 0:

                fingerprints.append(
                    (
                        f1,
                        f2,
                        dt,
                        t1
                    )
                )

    return fingerprints

# ==================================================
# HASH GENERATION
# ==================================================

def generate_hashes(
    fingerprints
):

    hashes = []

    for (
        f1,
        f2,
        dt,
        t1
    ) in fingerprints:

        hash_value = (
            f"{f1}|{f2}|{dt}"
        )

        hashes.append(
            (
                hash_value,
                t1
            )
        )

    return hashes

# ==================================================
# HASH MATCHING
# ==================================================

def match_song(
    query_hashes,
    hash_database
):

    votes = Counter()

    for hash_value, query_time in query_hashes:

        if hash_value not in hash_database:
            continue

        matches = hash_database[
            hash_value
        ]

        for song_id, db_time in matches:

            offset = (
                db_time -
                query_time
            )

            votes[
                (
                    song_id,
                    offset
                )
            ] += 1

    return votes

# ==================================================
# PREDICTION
# ==================================================

def predict_song(
    votes,
    song_mapping
):

    if len(votes) == 0:

        return None, 0, None

    best_match = votes.most_common(1)[0]

    song_id = best_match[0][0]

    vote_count = best_match[1]

    predicted_song = song_mapping[song_id]

    return (
        predicted_song,
        vote_count,
        song_id
    )
    
def recognize_audio(audio_path):

    freq_idx, time_idx, spectrogram = find_peaks(
        audio_path
    )

    fingerprints = generate_fingerprints(
        freq_idx,
        time_idx
    )

    query_hashes = generate_hashes(
        fingerprints
    )

    votes = match_song(
        query_hashes,
        hash_database
    )

    prediction, vote_count, winning_song_id = predict_song(
        votes,
        song_mapping
    )

    return prediction

# ==================================================
# TOP MATCHES
# ==================================================

def get_song_rankings(
    votes,
    song_mapping
):

    song_scores = Counter()

    for (
        song_id,
        offset
    ), count in votes.items():

        song_scores[
            song_id
        ] += count

    rankings = []

    for song_id, score in (
        song_scores.most_common()
    ):

        rankings.append(
            (
                song_mapping[song_id],
                score
            )
        )

    return rankings

def plot_spectrogram(
    spectrogram
):

    st.subheader("🎼 Spectrogram")

    S_db = librosa.amplitude_to_db(
        spectrogram,
        ref=np.max
    )

    fig, ax = plt.subplots(figsize=(9,3))

    img = librosa.display.specshow(
        S_db,
        sr=SR,
        x_axis="time",
        y_axis="log",
        cmap="magma",
        ax=ax
    )

    fig.colorbar(
        img,
        ax=ax,
        format="%+2.0f dB"
    )

    ax.set_title("Query Spectrogram")

    st.pyplot(fig)

    plt.close(fig)
    
def plot_constellation(
    spectrogram,
    freq_idx,
    time_idx
):

    st.subheader("✨ Constellation Map")

    S_db = librosa.amplitude_to_db(
        spectrogram,
        ref=np.max
    )

    fig, ax = plt.subplots(figsize=(9,3))

    img = librosa.display.specshow(
        S_db,
        sr=SR,
        hop_length=512,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
        ax=ax
    )

    times = librosa.frames_to_time(
        time_idx,
        sr=SR,
        hop_length=512
    )

    freqs = librosa.fft_frequencies(
        sr=SR
    )[freq_idx]

    ax.scatter(
        times,
        freqs,
        s=15,
        color="cyan",
        edgecolors="none"
    )

    fig.colorbar(
        img,
        ax=ax,
        format="%+2.0f dB"
    )

    ax.set_title("Constellation Map")

    st.pyplot(fig)

    plt.close(fig)
    
def plot_offset_histogram(
    offsets,
    offset_votes
):

    st.subheader("🎯 Match Explanation")

    if len(offsets) == 0:

        st.warning("No offset votes available.")

        return
    data = sorted(
        zip(offsets, offset_votes),
        key=lambda x: x[1],
        reverse=True
    )

    data = data[:12]

    offsets = [x[0] for x in data]
    votes = [x[1] for x in data]

    colors = ["royalblue"] * len(votes)
    colors[0] = "limegreen"

    fig, ax = plt.subplots(figsize=(9,3))

    bars = ax.barh(
        range(len(offsets)),
        votes,
        color=colors,
        edgecolor="black"
    )

    ax.set_yticks(range(len(offsets)))
    ax.set_yticklabels(offsets)

    ax.invert_yaxis()

    ax.set_xlabel("Matching Hash Votes")

    ax.set_ylabel("Time Offset")

    ax.set_title(
        "Offset Vote Distribution"
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    # Value labels
    for bar, vote in zip(bars, votes):

        ax.text(
            bar.get_width()+1,
            bar.get_y()+bar.get_height()/2,
            str(vote),
            va="center",
            fontsize=10
        )

    st.pyplot(fig)

    plt.close(fig)

    st.info(
        f"""
        ✅ Winning Offset : **{offsets[0]}**

        ✅ Matching Votes : **{votes[0]}**

        Most matching fingerprints align at the same
        time offset, producing the highest vote count.
        Therefore this song is selected as the final match.
        """
    )

# ==================================================
# LOAD DATABASE
# ==================================================

@st.cache_resource
def load_database():

    with open(
        "hash_database.pkl",
        "rb"
    ) as f:

        hash_database = pickle.load(f)

    with open(
        "song_mapping.pkl",
        "rb"
    ) as f:

        song_mapping = pickle.load(f)

    with open(
        "database_stats.pkl",
        "rb"
    ) as f:

        stats = pickle.load(f)

    return (
        hash_database,
        song_mapping,
        stats
    )
    
hash_database, song_mapping, stats = (
    load_database()
)


# ==================================================
# APP TABS
# ==================================================

tab_dashboard, tab_recognition, tab_database, tab_batch, tab_about = st.tabs(
    [
        "🏠 Dashboard",
        "🎵 Single Mode",
        "📂 Database",
        "⚡ Batch Mode",
        "ℹ About"
    ]
)

with tab_database:

    st.header("📂 Database Explorer")
    
    st.info(f"""
    📚 Songs Indexed : {stats["songs_indexed"]}

    🔑 Unique Hashes : {stats["unique_hashes"]}

    Use the expander below to browse all indexed songs.
    """)

    with st.expander(
        "🎵 View Songs in Database"
    ):

        songs = sorted(
            song_mapping.values()
        )

        for idx, song in enumerate(
            songs,
            start=1
        ):

            st.write(
                f"{idx}. {song.replace('.mp3','')}"
            )
            
with tab_dashboard:

    # -----------------------------------------
    # Hero Banner
    # -----------------------------------------

    st.markdown("""
    <div style="
    padding:35px;
    border-radius:20px;
    background:linear-gradient(135deg,#4F46E5,#7C3AED);
    color:white;
    text-align:center;
    margin-bottom:20px;
    ">

    <h1>🎵 Audio Fingerprinting System</h1>

    <p style="font-size:18px;">
    Shazam-inspired music recognition using
    hash-based audio fingerprinting.
    </p>

    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------
    # System Status
    # -----------------------------------------

    st.markdown("""
    <div class="info-card">

    <div class="info-title">
    🟢 System Status
    </div>

    <div class="info-row">
    <span class="info-label">Database</span>
    <span class="info-value">✅ Loaded</span>
    </div>

    <div class="info-row">
    <span class="info-label">Recognition Engine</span>
    <span class="info-value">✅ Ready</span>
    </div>

    <div class="info-row">
    <span class="info-label">Batch Recognition</span>
    <span class="info-value">✅ Available</span>
    </div>

    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------
    # System Overview
    # -----------------------------------------

    st.markdown(f"""
    <div class="info-card">

    <div class="info-title">
    📊 System Overview
    </div>

    <div class="info-row">
    <span class="info-label">Songs Indexed</span>
    <span class="info-value">{stats['songs_indexed']}</span>
    </div>

    <div class="info-row">
    <span class="info-label">Unique Hashes</span>
    <span class="info-value">{stats['unique_hashes']}</span>
    </div>

    <div class="info-row">
    <span class="info-label">Sampling Rate</span>
    <span class="info-value">{SR} Hz</span>
    </div>

    <div class="info-row">
    <span class="info-label">Recognition Method</span>
    <span class="info-value">Hash-Based Matching</span>
    </div>

    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------
    # Features
    # -----------------------------------------

    st.markdown("""
    <div class="info-card">

    <div class="info-title">
    🚀 Features
    </div>

    <div class="info-row">
    <span class="info-label">Single Song Recognition</span>
    <span class="info-value">✅</span>
    </div>

    <div class="info-row">
    <span class="info-label">Batch Recognition</span>
    <span class="info-value">✅</span>
    </div>

    <div class="info-row">
    <span class="info-label">Spectrogram Visualization</span>
    <span class="info-value">✅</span>
    </div>

    <div class="info-row">
    <span class="info-label">Constellation Map</span>
    <span class="info-value">✅</span>
    </div>

    <div class="info-row">
    <span class="info-label">Offset Voting Analysis</span>
    <span class="info-value">✅</span>
    </div>

    <div class="info-row">
    <span class="info-label">CSV Export</span>
    <span class="info-value">✅</span>
    </div>
    
    <div class="info-row">
    <span class="info-label">Database Explorer</span>
    <span class="info-value">✅</span>
    </div>

    </div>
    """, unsafe_allow_html=True)
    

with tab_recognition:
    st.header(
    "🎵 Song Recognition"
    )

    uploaded_file = st.file_uploader(
        "Upload MP3 File",
        type=["mp3"]
    )

    if uploaded_file:

        st.audio(uploaded_file)

        if st.button("Recognize Song"):

            start_time = time.time()

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp3"
            ) as tmp:

                tmp.write(
                    uploaded_file.read()
                )

                temp_path = tmp.name
            
            status = st.empty()
            
            progress = st.progress(0)

            status.info("Loading audio...")
            progress.progress(20)

            freq_idx, time_idx, spectrogram = (
                find_peaks(
                    temp_path
                )
            )
            
            status.info("Detecting spectral peaks...")
            progress.progress(40)
            
            plot_spectrogram(
                spectrogram
            )
            
            plot_constellation(
                spectrogram,
                freq_idx,
                time_idx
            )

            fingerprints = (
                generate_fingerprints(
                    freq_idx,
                    time_idx
                )
            )

            status.info("Generating fingerprints...")
            progress.progress(60)

            query_hashes = (
                generate_hashes(
                    fingerprints
                )
            )

            status.info("Matching hashes...")
            progress.progress(80)
            
            status.empty()

            votes = match_song(
                query_hashes,
                hash_database
            )

            prediction, vote_count, winning_song_id = (
                predict_song(
                    votes,
                    song_mapping
                )
            )
            
            offsets = []
            offset_votes = []

            for (song_id, offset), count in votes.items():

                if song_id == winning_song_id:

                    offsets.append(offset)
                    offset_votes.append(count)
                
            
            if prediction is None:

                st.error("❌ No matching song found.")

                st.stop()
            
            
            rankings = get_song_rankings(
                votes,
                song_mapping
            )

            total_votes = sum(
                score
                for _, score in rankings
            )

            if total_votes > 0:

                confidence = (
                    rankings[0][1]
                    /
                    total_votes
                ) * 100

            else:

                confidence = 0
                
            MIN_VOTES = 120

            MIN_CONFIDENCE = 25
            
            if vote_count < MIN_VOTES or confidence < MIN_CONFIDENCE:

                st.error(
                    """
            ❌ No reliable match found.

            The uploaded audio does not sufficiently
            match any song present in the database.
            """
                )

                st.stop()
                
            progress.progress(100)
            
            time.sleep(0.3)
            progress.empty()
            

            elapsed_time = (
                time.time()
                -
                start_time
            )

            st.markdown(f"""
            <div style="
            padding:18px;
            background:linear-gradient(135deg,#16A34A,#22C55E);
            border-radius:18px;
            text-align:center;
            color:white;
            margin-top:20px;
            margin-bottom:20px;
            ">

            <h2>🎵 Recognized Song</h2>

            <h1>{prediction.replace('.mp3','')}</h1>

            </div>
            """, unsafe_allow_html=True)
            
            
            st.subheader("📈 Recognition Statistics")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown(f"""
                <div class="result-card">

                <div class="result-title">

                Matching Votes

                </div>

                <div class="result-value">

                {vote_count}

                </div>

                </div>
                """,
                unsafe_allow_html=True)

            with col2:

                st.markdown(f"""
                <div class="result-card">

                <div class="result-title">

                Recognition Time

                </div>

                <div class="result-value">

                {elapsed_time:.2f}s

                </div>

                </div>
                """,
                unsafe_allow_html=True)

            with col3:

                st.markdown(f"""
                <div class="result-card">

                <div class="result-title">

                Confidence

                </div>

                <div class="result-value">

                {confidence:.1f}%

                </div>

                </div>
                """,
                unsafe_allow_html=True)
                
            plot_offset_histogram(
                offsets,
                offset_votes
            )
            
            st.subheader(
                "🏆 Top 5 Matches"
            )

            top_df = pd.DataFrame(

                rankings[:5],

                columns=[
                    "Song",
                    "Votes"
                ]
            )

            top_df["Song"] = (
                top_df["Song"]
                .str.replace(
                    ".mp3",
                    "",
                    regex=False
                )
            )
            
            st.info(
            """
            The table below lists the five songs with the
            highest accumulated offset votes. The song with
            the maximum vote count is selected as the final
            prediction.
            """
            )

            st.dataframe(
                top_df,
                use_container_width=True
            )
            
            st.subheader("📊 Vote Distribution")
            
            fig, ax = plt.subplots(
                figsize=(9,3)
            )

            ax.barh(
                top_df["Song"],
                top_df["Votes"],
                height=0.45
            )
            
            ax.grid(axis="x", alpha=0.3)
            
            ax.set_title("Top 5 Song Votes")

            ax.set_xlabel("Votes")

            st.pyplot(fig)
            
            plt.close(fig)
            
with tab_batch:

    st.header("⚡ Batch Recognition")
    
    st.info("""
    Upload multiple MP3 files for automatic
    recognition. The application will generate
    predictions for every file and export them
    as results.csv.
    """)

    uploaded_files = st.file_uploader(
        "Upload Multiple MP3 Files",
        type=["mp3"],
        accept_multiple_files=True
    )

    if uploaded_files:

        if st.button("Recognize All"):

            results = []

            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp3"
                ) as tmp:

                    tmp.write(uploaded_file.read())
                    temp_path = tmp.name

                prediction = recognize_audio(
                    temp_path
                )

                if prediction is None:
                    prediction = "Unknown"

                results.append(
                    {
                        "filename": uploaded_file.name,
                        "prediction": prediction.replace(
                            ".mp3",
                            ""
                        )
                    }
                )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            progress.empty()

            results_df = pd.DataFrame(
                results
            )

            st.success("✅ Batch Recognition Completed!")

            st.dataframe(
                results_df,
                use_container_width=True
            )

            csv = results_df.to_csv(
                index=False
            )

            st.download_button(
                "⬇ Download results.csv",
                csv,
                file_name="results.csv",
                mime="text/csv"
            )
            
with tab_about:

    st.title("About")

    st.markdown("---")

    st.header("🎵 About the Project")

    st.write("""
    This project implements a miniature Shazam-inspired
    Audio Fingerprinting System capable of recognizing
    songs from short audio clips.

    Instead of comparing raw waveforms, the system
    creates compact fingerprints from prominent
    spectral peaks and efficiently matches them against
    a precomputed song database using hash-based
    lookup and offset voting.
    """)

    st.markdown("---")

    st.header("⚙ Recognition Workflow")

    st.code(
    """
    Upload Audio
        │
        ▼
    Spectrogram
        │
        ▼
    Peak Detection
        │
        ▼
    Constellation Map
        │
        ▼
    Fingerprint Generation
        │
        ▼
    Hash Matching
        │
        ▼
    Offset Voting
        │
        ▼
    Recognized Song
    """
    )

    st.markdown("---")

    st.header("✨ Key Features")

    st.markdown("""
    ✅ Single Song Recognition

    ✅ Batch Recognition

    ✅ Spectrogram Visualization

    ✅ Constellation Map

    ✅ Offset Voting Analysis

    ✅ Top Match Ranking

    ✅ CSV Export
    """)

    st.markdown("---")

    st.header("🛠 Technology Stack")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
    ### Core Libraries

    • Streamlit

    • Librosa

    • NumPy

    • Pandas
    """)

    with col2:

        st.info("""
    ### Supporting Libraries

    • Matplotlib

    • SciPy

    • Pickle

    • Collections (Counter)
    """)

    st.markdown("---")

    st.header("📊 System Information")

    st.markdown(f"""
    <div class="info-card">

    <div class="info-title">

    System Parameters

    </div>

    <div class="info-row">

    <span class="info-label">Songs Indexed</span>

    <span class="info-value">{stats['songs_indexed']}</span>

    </div>

    <div class="info-row">

    <span class="info-label">Unique Hashes</span>

    <span class="info-value">{stats['unique_hashes']}</span>

    </div>

    <div class="info-row">

    <span class="info-label">Sampling Rate</span>

    <span class="info-value">{SR} Hz</span>

    </div>

    <div class="info-row">

    <span class="info-label">Peak Percentile</span>

    <span class="info-value">{PEAK_PERCENTILE}%</span>

    </div>

    <div class="info-row">

    <span class="info-label">Neighborhood Size</span>

    <span class="info-value">{PEAK_NEIGHBORHOOD_SIZE}</span>

    </div>

    <div class="info-row">

    <span class="info-label">Fan Value</span>

    <span class="info-value">{FAN_VALUE}</span>

    </div>

    </div>
    """,
    unsafe_allow_html=True)

    st.markdown("---")


    st.header("🎓 Project Information")

    st.markdown("""
    <div class="info-card">

    <div class="info-title">

    Project Details

    </div>
    
    <div class="info-row">

    <span class="info-label">Developers</span>

    <span class="info-value">ANMOL YADAV  ,  PRANEET AYUSH LAKRA</span>

    </div>

    <div class="info-row">

    <span class="info-label">Course</span>

    <span class="info-value">EE200  -  Signals, Systems and Networks</span>

    </div>

    <div class="info-row">

    <span class="info-label">Project</span>

    <span class="info-value">Audio Fingerprinting Application</span>

    </div>

    <div class="info-row">

    <span class="info-label">Framework</span>

    <span class="info-value">Streamlit</span>

    </div>

    <div class="info-row">

    <span class="info-label">Recognition</span>

    <span class="info-value">Hash-Based</span>

    </div>

    <div class="info-row">

    <span class="info-label">Matching</span>

    <span class="info-value">Offset Voting</span>

    </div>

    <div class="info-row">

    <span class="info-label">Institute</span>

    <span class="info-value">Indian Institute of Technology Kanpur</span>

    </div>

    </div>
    """,
    unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("---")

    st.info("""
    This application was developed as part of the
    EE200 Course Project to demonstrate a complete
    hash-based audio fingerprinting system using
    Streamlit.
    """)