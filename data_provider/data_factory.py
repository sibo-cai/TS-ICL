import os
import glob
from data_provider.data_loader import Dataset_tsicl, Dataset_YGTrip
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


data_dict = {
    'tsicl': Dataset_tsicl,
    'YGTrip': Dataset_YGTrip,
}


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, index):
        data = self.dataset[index]
        return (index, ) + data

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        return getattr(self.dataset, name)


def _make_loader(args, data_set, flag, batch_size, shuffle_flag, drop_last, use_prefetch=True):
    sampler = None
    if getattr(args, 'distributed', False):
        if flag == 'test':
            data_set = IndexedDataset(data_set)
        sampler = DistributedSampler(
            data_set,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=shuffle_flag,
            drop_last=drop_last
        )
        shuffle_flag = False

    loader_args = {
        'batch_size': batch_size,
        'shuffle': shuffle_flag,
        'num_workers': args.num_workers,
        'drop_last': drop_last,
        'pin_memory': args.use_gpu,
        'sampler': sampler,
    }
    if use_prefetch and args.num_workers > 0:
        loader_args['persistent_workers'] = True
        loader_args['prefetch_factor'] = 4

    data_loader = DataLoader(data_set, **loader_args)
    return data_loader, sampler


def data_provider(args, flag):
    Data = data_dict[args.data]

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size

    data_loader_list = []

    if args.data == 'tsicl':
        for f in sorted(glob.glob(f"{args.root_path}/*_{flag}.npy")):
            f = os.path.basename(f)
            terms = f.split('_')
            if len(terms) < 5:
                raise ValueError(f'Invalid file name: {f}')
            n_samples = int(terms[2])
            single_eval_pos = int(terms[3])
            data_set = Data(
                args = args,
                root_path=args.root_path,
                data_path=f,
                size=[args.seq_len, args.label_len, args.pred_len],
            )
            if getattr(args, 'is_main_process', True):
                print(f'read in => {f}, {len(data_set)}, n_samples={n_samples}, single_eval_pos={single_eval_pos}')

            data_loader, sampler = _make_loader(args, data_set, flag, batch_size, shuffle_flag, drop_last)

            data_loader_list.append([data_loader, n_samples, single_eval_pos, sampler])

    elif args.data == 'YGTrip':
        with open(os.path.join(args.root_path, args.data_path), 'r') as f:
            for i, a_line in enumerate(f):
                a_line = a_line.strip()
                if i == 0:
                    if getattr(args, 'is_main_process', True):
                        print('Header:', a_line)
                else:
                    if a_line.startswith('#'):
                        continue

                    if getattr(args, 'is_main_process', True):
                        print('read in data file =>', a_line)
                    infos = a_line.split(',')
                    city_index = int(infos[0])
                    line_index = int(infos[1])
                    data_file = infos[2]

                    data_set = Data(
                        root_path=args.root_path,
                        data_path=data_file,
                        line_index=line_index,
                        city_index=city_index,
                        flag=flag,
                        chunk_size=args.end_time_index - args.start_time_index,
                        train_n_day=args.train_n_day,
                        test_n_day=args.test_n_day,
                        day_mode=args.ygtrip_day_mode,
                    )
                    data_loader, sampler = _make_loader(
                        args, data_set, flag, batch_size, shuffle_flag, drop_last,
                        use_prefetch=getattr(args, 'distributed', False)
                    )
                    data_loader_list.append([data_loader, args.train_n_day+1, args.train_n_day, sampler])
    else:
        raise ValueError('Unsupported dataset type')

    return data_loader_list
