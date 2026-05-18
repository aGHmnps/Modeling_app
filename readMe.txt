************************* Statistical Distribution Modeling Tool*****************************
This tool provides statistical distribution analysis and modeling capabilities through an interactive Streamlit interface. Before using the tool, please ensure you have completed the setup steps below.

-------------------------------------
            Prerequisites
------------------------------------
**Python Installation:
This tool requires Python 3.8 or newer

A copy of the python executable setup file is in the .zip containing the tool's environment 

During installation, make sure to check the option "Add Python to PATH"

To verify installation, open Command Prompt and type: python --version

**First-Time Setup
Install Required Libraries:

Double-click the "libraries_install.bat" file to install all necessary Python libraries

This only needs to be done once, or when updating to a new version

The installation process may take a few minutes depending on your internet connection

Wait until the installation completes before closing the window

**Verify Installation:
The installation is successful if no error messages appear

If you encounter any errors, please refer to the Troubleshooting section below

----------------------------------------------------------------------------------
*************************** Running the Tool *************************************
----------------------------------------------------------------------------------
**Launch the Application:

Double-click the "run_streamlit_app.bat" file

A file selection dialog will open

Navigate to and select the Python file (usually "modelisation_py.py")

The Streamlit interface will launch in your default web browser

**Using the Tool:

Upload your data using the interface

Follow the on-screen instructions to analyze and model your data

Results can be downloaded or viewed directly in the application

-----------------------------------------------------------------------------
############################# Troubleshooting ###############################
-----------------------------------------------------------------------------
**Python Not Found:
Ensure Python is installed and added to your system PATH
Try reinstalling Python with the "Add Python to PATH" option checked

**Library Installation Errors:
Check your internet connection
Try running the "libraries_install.bat" file as Administrator
If specific errors persist, manually install libraries using:
Example
pip install streamlit pandas numpy scipy matplotlib statsmodels

**Application Won't Start:
Ensure all prerequisites are installed correctly
Check if another application is using port 8501 (default Streamlit port)
Try closing and reopening the Command Prompt window

**Additional Information
Data files should be in Excel (.xlsx) format
For large datasets, the analysis may take several minutes
Results can be exported as CSV files for further analysis
For more detailed information about the statistical methods used, please refer to the documentation available in the application's "Documentation and Help" tab.
