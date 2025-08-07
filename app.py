
from flask import Flask, render_template, request
import os
from idiyappam_untangle import untangle_all
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = f"{uuid.uuid4().hex}.jpg"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            untangle_all(filepath)  # This displays outputs via matplotlib
            return render_template('index.html', filename=filename)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
