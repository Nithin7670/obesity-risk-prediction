#!/usr/bin/env python
import sys
print("Starting import tests...", flush=True)

print("1. Testing os import...", flush=True)
import os
print("   OK", flush=True)

print("2. Testing secrets import...", flush=True)
import secrets
print("   OK", flush=True)

print("3. Testing pandas import...", flush=True)
import pandas as pd
print("   OK", flush=True)

print("4. Testing numpy import...", flush=True)
import numpy as np
print("   OK", flush=True)

print("5. Testing joblib import...", flush=True)
import joblib
print("   OK", flush=True)

print("6. Testing io import...", flush=True)
import io
print("   OK", flush=True)

print("7. Testing base64 import...", flush=True)
import base64
print("   OK", flush=True)

print("8. Testing matplotlib import...", flush=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
print("   OK", flush=True)

print("9. Testing flask imports...", flush=True)
from flask import Flask, render_template, request, redirect, url_for, flash, session
print("   OK", flush=True)

print("10. Testing flask_sqlalchemy import...", flush=True)
from flask_sqlalchemy import SQLAlchemy
print("   OK", flush=True)

print("11. Testing flask_login imports...", flush=True)
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
print("   OK", flush=True)

print("12. Testing werkzeug imports...", flush=True)
from werkzeug.security import generate_password_hash, check_password_hash
print("   OK", flush=True)

print("13. Testing lime import...", flush=True)
import lime
import lime.lime_tabular
print("   OK", flush=True)

print("14. Testing warnings import...", flush=True)
import warnings
warnings.filterwarnings('ignore')
print("   OK", flush=True)

print("\nAll imports successful!")
