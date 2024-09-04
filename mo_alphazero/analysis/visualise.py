import os
import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt


def plot_metric(
        dataframes,
        metadata,
        algs,
        axes,
        y_log=True,
        x_log=True,
        show_title=False,
        filetype='pdf'
):
    fig = plt.figure(figsize=(10, 5))

    for alg_id in algs:
        ax = sns.lineplot(
            x=axes['x']['column'],
            y=axes['y']['column'],
            linewidth=2.0,
            data=dataframes[alg_id],
            errorbar='pi',
            label=algs[alg_id]['label'],
            color=algs[alg_id]['color']
        )

    # set labels.
    plt.xlabel(axes['x']['title'], fontsize='15')
    plt.ylabel(axes['y']['title'], fontsize='15')
    if show_title:
        plt.title(metadata['title'], fontsize='15')

    if y_log:
        plt.yscale('log')
    if x_log:
        plt.xscale('log')

    os.makedirs('plots', exist_ok=True)
    plot_name = f"plots/{metadata['filename']}_{axes['y']['column']}.{filetype}"
    plt.setp(ax.get_legend().get_texts(), fontsize='15')
    plt.savefig(plot_name, dpi=fig.dpi, bbox_inches="tight")
    plt.clf()


if __name__ == '__main__':
    algs = {
        'scalar_mo_az': {
            'label': 'SAZ',
            'color': '#1f77b4',
        },
        'scalar_mo_gz': {
            'label': 'SGAZ',
            'color': '#ff7f0e',
        },
        'dist_mo_az': {
            'label': 'DAZ',
            'color': '#2ca02c',
        },
        'dist_mo_gz': {
            'label': 'DGAZ',
            'color': '#d62728',
        },
    }
    metadata = {
        'deep-sea-treasure-concave-v0':
            {'title': 'DST $d=2$', 'filename': 'dst'},
        'deep-sea-treasure-concave-v0-stochastic':
            {'title': 'DST-S $d=2$', 'filename': 'dst_s'},
        'mosame_game_v0':
            {'title': 'MO-SameGame $d=3$', 'filename': 'mosamegame'},
    }
    utility_fns = ['linear', 'leontief']
    axes = {
        'y': {
            'title': 'Expected Utility',
            'column': 'neu'
        },
        'x': {
            'title': 'Iteration',
            'column': 'iter'
        }
    }

    filetype = 'pdf'
    show_title = False
    for env_id in metadata:
        for utility_fn in utility_fns:
            print(f'Plotting {env_id} - {utility_fn}')
            dataframes = {}
            for agent_type in algs:
                data = pd.read_csv(f'data/{env_id}/{utility_fn}/{agent_type}.csv')
                dataframes[agent_type] = data
            env_id_data = dict()
            env_id_data['title'] = f'{metadata[env_id]["title"]} - {utility_fn}'
            env_id_data['filename'] = f'{metadata[env_id]["filename"]}_{utility_fn}'
            plot_metric(
                dataframes,
                env_id_data,
                algs,
                axes,
                y_log=False,
                x_log=False,
                show_title=show_title,
                filetype=filetype
            )
    print('Done')
