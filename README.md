# MAV Visual-Inertial Odometry

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the virtual environment

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Program

**Default (uses `AGZ` directory, place next to the python file):**
```bash
python main.py
```

**Custom data directory:**
```bash
python main.py --base_dir MyFolder
```

The `base_dir` argument should point to a folder with the following structure:
```
MyFolder/
├── MAV Images/
│   └── *.jpg
└── Log Files/
    ├── OnboardGPS.csv
    ├── BarometricPressure.csv
    ├── GroundTruthAGL.csv
    ├── RawAccel.csv
    └── RawGyro.csv
```
