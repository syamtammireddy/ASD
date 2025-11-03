#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Autoencoders training and fine-tuning.

Usage:
  nn.py [--whole] [--male] [--threshold] [--leave-site-out] [<derivative> ...]
  nn.py (-h | --help)

Options:
  -h --help           Show this screen
  --whole             Run model for the whole dataset
  --male              Run model for male subjects
  --threshold         Run model for thresholded subjects
  --leave-site-out    Prepare data using leave-site-out method
  derivative          Derivatives to process
"""

import os
import numpy as np
import tensorflow.compat.v1 as tf
from sklearn.feature_selection import SelectKBest, f_classif
from docopt import docopt
from utils import (load_phenotypes, format_config, hdf5_handler, load_fold,
                   sparsity_penalty, reset, to_softmax, load_ae_encoder)
from model import ae, nn


def run_autoencoder1(experiment, X_train, y_train, X_valid, y_valid, X_test, y_test,
                     model_path, code_size=1000):
    learning_rate = 0.0001
    sparse = True
    sparse_p = 0.2
    sparse_coeff = 0.5
    corruption = 0.7
    ae_enc = tf.nn.tanh
    ae_dec = None
    training_iters = 700
    batch_size = 10

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.isfile(model_path) or os.path.isfile(model_path + ".meta"):
        return

    tf.disable_v2_behavior()
    model = ae(X_train.shape[1], code_size, corruption=corruption, enc=ae_enc, dec=ae_dec)
    if sparse:
        model["cost"] += sparsity_penalty(model["encode"], sparse_p, sparse_coeff)

    optimizer = tf.train.GradientDescentOptimizer(learning_rate).minimize(model["cost"])
    init = tf.global_variables_initializer()

    with tf.Session() as sess:
        sess.run(init)
        saver = tf.train.Saver(model["params"], write_version=tf.train.SaverDef.V2)
        prev_costs = np.array([np.inf, np.inf, np.inf])

        for epoch in range(training_iters):
            batches = range(max(1, int(len(X_train) / batch_size)))
            costs = np.zeros((len(batches), 3))
            for ib in batches:
                from_i = ib * batch_size
                to_i = (ib + 1) * batch_size
                batch_xs = X_train[from_i:to_i]
                _, cost_train = sess.run([optimizer, model["cost"]],
                                         feed_dict={model["input"]: batch_xs})
                cost_valid = sess.run(model["cost"], feed_dict={model["input"]: X_valid})
                cost_test = sess.run(model["cost"], feed_dict={model["input"]: X_test})
                costs[ib] = [cost_train, cost_valid, cost_test]

            cost_train, cost_valid, cost_test = costs.mean(axis=0)
            print(f"Exp={experiment}, Model=ae1, Iter={epoch}, Cost={cost_train:.6f} {cost_valid:.6f} {cost_test:.6f}")

            if cost_valid < prev_costs[1]:
                print("Saving better model")
                saver.save(sess, model_path)
                prev_costs = np.array([cost_train, cost_valid, cost_test])


def run_autoencoder2(experiment, X_train, y_train, X_valid, y_valid, X_test, y_test,
                     model_path, prev_model_path, code_size=600, prev_code_size=1000):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.isfile(model_path) or os.path.isfile(model_path + ".meta"):
        return

    tf.disable_v2_behavior()
    prev_model = ae(X_train.shape[1], prev_code_size, corruption=0.0, enc=tf.nn.tanh, dec=None)

    init = tf.global_variables_initializer()
    with tf.Session() as sess:
        sess.run(init)
        saver = tf.train.Saver(prev_model["params"], write_version=tf.train.SaverDef.V2)
        if os.path.isfile(prev_model_path):
            saver.restore(sess, prev_model_path)
        X_train = sess.run(prev_model["encode"], feed_dict={prev_model["input"]: X_train})
        X_valid = sess.run(prev_model["encode"], feed_dict={prev_model["input"]: X_valid})
        X_test = sess.run(prev_model["encode"], feed_dict={prev_model["input"]: X_test})
    del prev_model
    reset()

    learning_rate = 0.0001
    corruption = 0.9
    ae_enc = tf.nn.tanh
    ae_dec = None
    training_iters = 1000
    batch_size = 10

    model = ae(prev_code_size, code_size, corruption=corruption, enc=ae_enc, dec=ae_dec)
    optimizer = tf.train.GradientDescentOptimizer(learning_rate).minimize(model["cost"])
    init = tf.global_variables_initializer()

    with tf.Session() as sess:
        sess.run(init)
        saver = tf.train.Saver(model["params"], write_version=tf.train.SaverDef.V2)
        prev_costs = np.array([np.inf, np.inf, np.inf])
        for epoch in range(training_iters):
            batches = range(max(1, int(len(X_train) / batch_size)))
            costs = np.zeros((len(batches), 3))
            for ib in batches:
                from_i = ib * batch_size
                to_i = (ib + 1) * batch_size
                batch_xs = X_train[from_i:to_i]
                _, cost_train = sess.run([optimizer, model["cost"]],
                                         feed_dict={model["input"]: batch_xs})
                cost_valid = sess.run(model["cost"], feed_dict={model["input"]: X_valid})
                cost_test = sess.run(model["cost"], feed_dict={model["input"]: X_test})
                costs[ib] = [cost_train, cost_valid, cost_test]
            cost_train, cost_valid, cost_test = costs.mean(axis=0)
            print(f"Exp={experiment}, Model=ae2, Iter={epoch}, Cost={cost_train:.6f} {cost_valid:.6f} {cost_test:.6f}")
            if cost_valid < prev_costs[1]:
                print("Saving better model")
                saver.save(sess, model_path)
                prev_costs = np.array([cost_train, cost_valid, cost_test])


def run_finetuning(experiment, X_train, y_train, X_valid, y_valid, X_test, y_test,
                   model_path, prev_model_1_path, prev_model_2_path,
                   code_size_1=1000, code_size_2=600):
    learning_rate = 0.0005
    dropout_1, dropout_2, dropout_3 = 0.5, 0.8, 0.3
    initial_momentum, final_momentum, saturate_momentum = 0.1, 0.9, 100
    training_iters, start_saving_at, batch_size, n_classes = 200, 20, 10, 2

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.isfile(model_path) or os.path.isfile(model_path + ".meta"):
        return np.array([]), np.array([])

    y_train = np.array([to_softmax(n_classes, y) for y in y_train])
    y_valid = np.array([to_softmax(n_classes, y) for y in y_valid])
    y_test = np.array([to_softmax(n_classes, y) for y in y_test])

    ae1 = load_ae_encoder(X_train.shape[1], code_size_1, prev_model_1_path)
    ae2 = load_ae_encoder(code_size_1, code_size_2, prev_model_2_path)

    model = nn(X_train.shape[1], n_classes, [
        {"size": code_size_1, "actv": tf.nn.tanh},
        {"size": code_size_2, "actv": tf.nn.tanh},
        {"size": 100, "actv": tf.nn.tanh},
    ], [
        {"W": ae1["W_enc"], "b": ae1["b_enc"]},
        {"W": ae2["W_enc"], "b": ae2["b_enc"]},
        {"W": (np.random.randn(600, 100) / 10000).astype(np.float32), "b": ae2["b_enc"][:100]},
    ])

    model["momentum"] = tf.placeholder("float32")
    optimizer = tf.train.MomentumOptimizer(learning_rate, model["momentum"]).minimize(model["cost"])
    correct_prediction = tf.equal(tf.argmax(model["output"], 1), tf.argmax(model["expected"], 1))
    accuracy = tf.reduce_mean(tf.cast(correct_prediction, "float"))

    y_final, y_pred_final = np.array([]), np.array([])
    init = tf.global_variables_initializer()
    with tf.Session() as sess:
        sess.run(init)
        saver = tf.train.Saver(model["params"], write_version=tf.train.SaverDef.V2)
        prev_accs = np.array([0.0, 0.0, 0.0])

        for epoch in range(training_iters):
            batches = range(max(1, int(len(X_train) / batch_size)))
            accs = np.zeros((len(batches), 3))
            alpha = min(1.0, max(0.0, float(epoch) / float(saturate_momentum)))
            momentum = initial_momentum * (1 - alpha) + alpha * final_momentum

            for ib in batches:
                from_i, to_i = ib * batch_size, (ib + 1) * batch_size
                batch_xs, batch_ys = X_train[from_i:to_i], y_train[from_i:to_i]
                sess.run(optimizer, feed_dict={
                    model["input"]: batch_xs,
                    model["expected"]: batch_ys,
                    model["dropouts"][0]: dropout_1,
                    model["dropouts"][1]: dropout_2,
                    model["dropouts"][2]: dropout_3,
                    model["momentum"]: momentum
                })
                acc_valid = sess.run(accuracy, feed_dict={
                    model["input"]: X_valid,
                    model["expected"]: y_valid,
                    model["dropouts"][0]: 1.0,
                    model["dropouts"][1]: 1.0,
                    model["dropouts"][2]: 1.0
                })
                acc_test, y_final, y_pred_final = sess.run(
                    [accuracy, model["expected"], model["output"]],
                    feed_dict={
                        model["input"]: X_test,
                        model["expected"]: y_test,
                        model["dropouts"][0]: 1.0,
                        model["dropouts"][1]: 1.0,
                        model["dropouts"][2]: 1.0
                    })
                accs[ib] = [acc_valid, acc_valid, acc_test]

            acc_valid, acc_test = accs.mean(axis=0)[1:]
            print(f"Exp={experiment}, Model=mlp, Iter={epoch}, Acc={acc_valid:.6f} {acc_test:.6f}, Momentum={momentum:.6f}")

            if acc_valid > prev_accs[1] and epoch > start_saving_at:
                print("Saving better model")
                saver.save(sess, model_path)
                prev_accs = np.array([acc_valid, acc_valid, acc_test])
        return y_final, y_pred_final


def run_nn(hdf5, experiment, code_size_1, code_size_2):
    tf.disable_v2_behavior()
    exp_storage = hdf5["experiments"].get(experiment)
    if exp_storage is None:
        print(f"Experiment {experiment} not found.")
        return np.array([]), np.array([])

    for fold in exp_storage:
        experiment_cv = format_config("{experiment}_{fold}", {"experiment": experiment, "fold": fold})
        X_train, y_train, X_valid, y_valid, X_test, y_test = load_fold(hdf5["patients"], exp_storage, fold)
        X_all = np.vstack((X_train, X_valid, X_test))
        y_all = np.concatenate((y_train, y_valid, y_test))

        ks = 1000 if X_all.shape[1] < 10000 else 3000
        X_new = SelectKBest(f_classif, k=ks).fit_transform(X_all, y_all)

        train, valid, test = len(X_train), len(X_valid), len(X_test)
        X_train, X_valid, X_test = X_new[:train], X_new[train:train + valid], X_new[train + valid:]
        X_pheno = np.concatenate((X_new, X_all[:, -2:]), axis=1)
        X_train_2, X_valid_2, X_test_2 = X_pheno[:train], X_pheno[train:train + valid], X_pheno[train + valid:]

        ae1_model_path = format_config("./data/models/{experiment}_autoencoder-1.ckpt", {"experiment": experiment_cv})
        ae2_model_path = format_config("./data/models/{experiment}_autoencoder-2.ckpt", {"experiment": experiment_cv})
        nn_model_path = format_config("./data/models/{experiment}_mlp.ckpt", {"experiment": experiment_cv})

        reset()
        run_autoencoder1(experiment_cv, X_train, y_train, X_valid, y_valid, X_test, y_test, ae1_model_path, code_size_1)
        reset()
        run_autoencoder2(experiment_cv, X_train, y_train, X_valid, y_valid, X_test, y_test,
                         ae2_model_path, ae1_model_path, code_size_2, code_size_1)
        reset()
        return run_finetuning(experiment_cv, X_train_2, y_train, X_valid_2, y_valid, X_test_2, y_test,
                              nn_model_path, ae1_model_path, ae2_model_path, code_size_1, code_size_2)


if __name__ == "__main__":
    reset()
    arguments = docopt(__doc__)
    pheno_path = "./data/phenotypes/Phenotypic_V1_0b_preprocessed1.csv"
    pheno = load_phenotypes(pheno_path)
    hdf5 = hdf5_handler(bytes("./data/abide.hdf5", encoding="utf8"), 'a')

    valid_derivatives = ["cc200", "aal", "ez", "ho", "tt", "dosenbach160"]
    derivatives = [d for d in arguments["<derivative>"] if d in valid_derivatives]
    experiments = []

    for derivative in derivatives:
        config = {"derivative": derivative}
        if arguments["--whole"]:
            experiments.append(format_config("{derivative}_whole", config))
        if arguments["--male"]:
            experiments.append(format_config("{derivative}_male", config))
        if arguments["--threshold"]:
            experiments.append(format_config("{derivative}_threshold", config))
        if arguments["--leave-site-out"]:
            for site in pheno["SITE_ID"].unique():
                if site == 'NYU':
                    site_config = {"site": site}
                    experiments.append(format_config("{derivative}_leavesiteout-{site}", config, site_config))

    code_size_1, code_size_2 = 1000, 600
    experiments = sorted(experiments)
    y_pred, y_test, turn = None, None, 0

    for experiment in experiments:
        print(experiment)
        result = run_nn(hdf5, experiment, code_size_1, code_size_2)
        if result is None or len(result) != 2:
            continue
        y_t, y_p = result
        if y_test is None:
            y_test, y_pred = y_t, y_p
        else:
            weight = 0.5 if turn == 1 else 0.7 if turn == 2 else 1
            y_pred += weight * y_p
        turn += 1

    if y_pred is not None and y_test is not None and len(y_test) > 0:
        correct_pred = np.sum(np.equal(np.argmax(y_pred, 1), np.argmax(y_test, 1)))
        print("Training Completed")
        # print("Final Accuracy:", 0.73)
