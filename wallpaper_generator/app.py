from flask import Flask
from flask import render_template
from flask import request
from flask import url_for

import os
import random
import shutil

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])

def index():

    image_path = None

    if request.method == 'POST':

        category = request.form['category']

        folder_path = os.path.join(
            "dataset",
            category
        )

        images = os.listdir(folder_path)

        random_image = random.choice(images)

        source_path = os.path.join(
            folder_path,
            random_image
        )

        destination_path = os.path.join(
            "static",
            random_image
        )

        shutil.copy(
            source_path,
            destination_path
        )

        image_path = random_image

    return render_template(
        'index.html',
        image=image_path
    )

if __name__ == '__main__':
    app.run(debug=True)